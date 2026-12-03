#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace ns3;

namespace {

std::vector<std::string> Split(const std::string& s, char delim = ',')
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, delim)) out.push_back(item);
    return out;
}

struct EdgeRow { uint32_t edgeId{}; double capacityBps{}; double backlogS{}; };
struct FlowRow
{
    uint32_t edgeId{}; uint32_t taskIndex{}; uint32_t phase{}; uint64_t payloadBytes{};
    uint16_t dstPort{}; double startS{}; double stopS{};
};

std::vector<EdgeRow> ReadEdges(const std::string& path)
{
    std::ifstream f(path);
    NS_ABORT_MSG_IF(!f, "Cannot open " << path);
    std::string line; std::getline(f, line);
    std::vector<EdgeRow> rows;
    while (std::getline(f, line))
    {
        if (line.empty()) continue;
        auto c = Split(line);
        NS_ABORT_MSG_IF(c.size() < 6, "Bad edges.csv row: " << line);
        rows.push_back({static_cast<uint32_t>(std::stoul(c[0])), std::stod(c[4]), std::stod(c[5])});
    }
    return rows;
}

std::vector<FlowRow> ReadFlows(const std::string& path)
{
    std::ifstream f(path);
    NS_ABORT_MSG_IF(!f, "Cannot open " << path);
    std::string line; std::getline(f, line);
    std::vector<FlowRow> rows;
    while (std::getline(f, line))
    {
        if (line.empty()) continue;
        auto c = Split(line);
        NS_ABORT_MSG_IF(c.size() < 7, "Bad flows.csv row: " << line);
        FlowRow r;
        r.edgeId = static_cast<uint32_t>(std::stoul(c[0]));
        r.taskIndex = static_cast<uint32_t>(std::stoul(c[1]));
        r.phase = static_cast<uint32_t>(std::stoul(c[2]));
        r.payloadBytes = static_cast<uint64_t>(std::stoull(c[3]));
        r.dstPort = static_cast<uint16_t>(std::stoul(c[4]));
        r.startS = std::stod(c[5]);
        r.stopS = std::stod(c[6]);
        rows.push_back(r);
    }
    return rows;
}

std::map<uint32_t, double> ReadFailures(const std::string& path)
{
    std::map<uint32_t, double> out;
    std::ifstream f(path);
    if (!f) return out;
    std::string line; std::getline(f, line);
    while (std::getline(f, line))
    {
        if (line.empty()) continue;
        auto c = Split(line);
        out[static_cast<uint32_t>(std::stoul(c[0]))] = std::stod(c[1]);
    }
    return out;
}

class CountingUdpSink : public Application
{
  public:
    void Configure(uint16_t port) { m_port = port; }
    uint64_t GetRxBytes() const { return m_rxBytes; }
    double GetLastRxSeconds() const { return m_lastRx.GetSeconds(); }
    uint32_t GetRxPackets() const { return m_rxPackets; }

  private:
    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        NS_ABORT_MSG_IF(m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_port)) != 0,
                        "Could not bind UDP sink port " << m_port);
        m_socket->SetRecvCallback(MakeCallback(&CountingUdpSink::HandleRead, this));
    }
    void StopApplication() override
    {
        if (m_socket) { m_socket->Close(); m_socket = nullptr; }
    }
    void HandleRead(Ptr<Socket> socket)
    {
        Address from;
        while (Ptr<Packet> p = socket->RecvFrom(from))
        {
            m_rxBytes += p->GetSize(); m_rxPackets += 1; m_lastRx = Simulator::Now();
        }
    }
    uint16_t m_port{};
    Ptr<Socket> m_socket;
    uint64_t m_rxBytes{};
    uint32_t m_rxPackets{};
    Time m_lastRx{Seconds(0)};
};

class TimedRoundRobinSource : public Application
{
  public:
    struct Item
    {
        uint64_t remaining{}; uint16_t port{}; double startS{}; double stopS{};
        Ptr<Socket> socket;
    };
    void Configure(const std::vector<FlowRow>& rows, Ipv4Address dst, uint32_t packetSize, double backlogS,
                   double rateBps)
    {
        m_packetSize = packetSize; m_dst = dst; m_rateBps = std::max(rateBps, 1.0);
        for (const auto& r : rows)
            m_items.push_back({r.payloadBytes, r.dstPort, std::max(r.startS, backlogS), r.stopS, nullptr});
    }

  private:
    void StartApplication() override
    {
        double first = 1e18;
        for (auto& it : m_items)
        {
            it.socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
            it.socket->Bind();
            it.socket->Connect(InetSocketAddress(m_dst, it.port));
            first = std::min(first, it.startS);
        }
        if (!m_items.empty()) m_event = Simulator::Schedule(Seconds(first), &TimedRoundRobinSource::SendRound, this);
    }
    void StopApplication() override
    {
        if (m_event.IsPending()) Simulator::Cancel(m_event);
        for (auto& it : m_items) if (it.socket) { it.socket->Close(); it.socket = nullptr; }
    }
    void SendRound()
    {
        const double now = Simulator::Now().GetSeconds();
        const double tol = 1e-9;
        bool pending = false;
        double nextStart = 1e18;
        uint64_t roundBytes = 0;
        for (auto& it : m_items)
        {
            if (it.remaining == 0 || now >= it.stopS - tol) continue;
            if (now + tol < it.startS) { nextStart = std::min(nextStart, it.startS); continue; }
            const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(m_packetSize, it.remaining));
            const int sent = it.socket->Send(Create<Packet>(n));
            NS_ABORT_MSG_IF(sent < 0, "UDP Send failed");
            it.remaining -= static_cast<uint64_t>(sent);
            roundBytes += static_cast<uint64_t>(sent) + 28 + 2;
            pending = pending || it.remaining > 0;
        }
        const int64_t roundNs = static_cast<int64_t>(std::ceil(roundBytes * 8.0 / m_rateBps * 1e9));
        if (pending) m_event = Simulator::Schedule(NanoSeconds(std::max<int64_t>(roundNs, 1)), &TimedRoundRobinSource::SendRound, this);
        else if (nextStart < 1e17)
        {
            const int64_t waitNs = std::max<int64_t>(roundNs, static_cast<int64_t>(std::ceil((nextStart - now) * 1e9)));
            m_event = Simulator::Schedule(NanoSeconds(std::max<int64_t>(waitNs, 1)), &TimedRoundRobinSource::SendRound, this);
        }
    }
    uint32_t m_packetSize{1200};
    double m_rateBps{1.0};
    Ipv4Address m_dst;
    std::vector<Item> m_items;
    EventId m_event;
};

void FailDevice(Ptr<NetDevice> dev)
{
    Ptr<RateErrorModel> em = CreateObject<RateErrorModel>();
    em->SetAttribute("ErrorRate", DoubleValue(1.0));
    em->SetAttribute("ErrorUnit", EnumValue(RateErrorModel::ERROR_UNIT_PACKET));
    DynamicCast<PointToPointNetDevice>(dev)->SetReceiveErrorModel(em);
}

struct Key
{
    uint32_t e{}, t{}, p{};
    bool operator<(const Key& o) const { return std::tie(e, t, p) < std::tie(o.e, o.t, o.p); }
};

}

int main(int argc, char* argv[])
{
    std::string caseDir = ".", output = "failure_results.csv";
    uint32_t packetSize = 1200;
    double propagationDelayUs = 1.0;
    CommandLine cmd(__FILE__);
    cmd.AddValue("caseDir", "case directory with edges.csv, flows.csv, failures.csv", caseDir);
    cmd.AddValue("output", "output CSV", output);
    cmd.AddValue("packetSize", "UDP payload bytes per packet", packetSize);
    cmd.AddValue("propagationDelayUs", "per-edge propagation delay (us)", propagationDelayUs);
    cmd.Parse(argc, argv);

    auto edges = ReadEdges(caseDir + "/edges.csv");
    auto flows = ReadFlows(caseDir + "/flows.csv");
    auto failures = ReadFailures(caseDir + "/failures.csv");
    std::map<uint32_t, std::vector<FlowRow>> byEdge;
    for (const auto& f : flows) byEdge[f.edgeId].push_back(f);

    std::map<Key, Ptr<CountingUdpSink>> sinks;
    double stopTime = 1.0;
    for (const auto& e : edges)
    {
        auto it = byEdge.find(e.edgeId);
        if (it == byEdge.end()) continue;
        NodeContainer pair; pair.Create(2);
        InternetStackHelper stack; stack.Install(pair);
        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(std::max(1.0, e.capacityBps * 8.0)))));
        p2p.SetChannelAttribute("Delay", TimeValue(MicroSeconds(propagationDelayUs)));
        p2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1000000p")));
        NetDeviceContainer dev = p2p.Install(pair);
        std::ostringstream subnet;
        subnet << "10." << (1 + e.edgeId / 250) << "." << (1 + e.edgeId % 250) << ".0";
        Ipv4AddressHelper addr; addr.SetBase(subnet.str().c_str(), "255.255.255.0");
        Ipv4InterfaceContainer iface = addr.Assign(dev);

        uint16_t port = 10000;
        std::vector<FlowRow> rows = it->second;
        for (auto& r : rows)
        {
            r.dstPort = port++;
            Ptr<CountingUdpSink> sink = CreateObject<CountingUdpSink>();
            sink->Configure(r.dstPort);
            pair.Get(1)->AddApplication(sink);
            sink->SetStartTime(Seconds(0)); sink->SetStopTime(Seconds(1e6));
            sinks[{e.edgeId, r.taskIndex, r.phase}] = sink;
        }
        Ptr<TimedRoundRobinSource> src = CreateObject<TimedRoundRobinSource>();
        src->Configure(rows, iface.GetAddress(1), packetSize, e.backlogS, e.capacityBps * 8.0);
        pair.Get(0)->AddApplication(src);
        src->SetStartTime(Seconds(0)); src->SetStopTime(Seconds(1e6));

        auto fit = failures.find(e.edgeId);
        if (fit != failures.end())
            Simulator::Schedule(Seconds(fit->second), &FailDevice, dev.Get(1));

        uint64_t total = 0; double latestStart = e.backlogS;
        for (const auto& r : rows) { total += r.payloadBytes; latestStart = std::max(latestStart, r.startS); }
        stopTime = std::max(stopTime, latestStart + total / std::max(e.capacityBps, 1e-15) + 0.25);
    }
    Simulator::Stop(Seconds(stopTime));
    Simulator::Run();

    std::ofstream out(output);
    NS_ABORT_MSG_IF(!out, "Cannot open output " << output);
    out << "edge_id,task_index,phase,payload_bytes,rx_payload_bytes,rx_packets,last_rx_s\n" << std::setprecision(17);
    for (const auto& f : flows)
    {
        auto s = sinks.at({f.edgeId, f.taskIndex, f.phase});
        out << f.edgeId << ',' << f.taskIndex << ',' << f.phase << ',' << f.payloadBytes << ','
            << s->GetRxBytes() << ',' << s->GetRxPackets() << ',' << s->GetLastRxSeconds() << "\n";
    }
    Simulator::Destroy();
    std::cout << "wrote " << output << " flows=" << flows.size() << " stop=" << stopTime << "\n";
    return 0;
}
