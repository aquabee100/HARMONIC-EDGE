#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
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
    while (std::getline(ss, item, delim))
    {
        out.push_back(item);
    }
    return out;
}

struct EdgeRow
{
    uint32_t edgeId{};
    double capacityBps{};
    double backlogS{};
};

struct TrafficRow
{
    uint32_t edgeId{};
    uint32_t taskIndex{};
    uint64_t payloadBytes{};
    uint16_t dstPort{};
};

std::vector<EdgeRow> ReadEdges(const std::string& path)
{
    std::ifstream f(path);
    NS_ABORT_MSG_IF(!f, "Cannot open " << path);
    std::string line;
    std::getline(f, line);
    std::vector<EdgeRow> rows;
    while (std::getline(f, line))
    {
        if (line.empty()) continue;
        auto c = Split(line);
        NS_ABORT_MSG_IF(c.size() < 6, "Bad edges.csv row: " << line);
        EdgeRow r;
        r.edgeId = static_cast<uint32_t>(std::stoul(c[0]));
        r.capacityBps = std::stod(c[4]);
        r.backlogS = std::stod(c[5]);
        rows.push_back(r);
    }
    return rows;
}

std::vector<TrafficRow> ReadTraffic(const std::string& path)
{
    std::ifstream f(path);
    NS_ABORT_MSG_IF(!f, "Cannot open " << path);
    std::string line;
    std::getline(f, line);
    std::vector<TrafficRow> rows;
    while (std::getline(f, line))
    {
        if (line.empty()) continue;
        auto c = Split(line);
        NS_ABORT_MSG_IF(c.size() < 8, "Bad traffic.csv row: " << line);
        TrafficRow r;
        r.edgeId = static_cast<uint32_t>(std::stoul(c[0]));
        r.taskIndex = static_cast<uint32_t>(std::stoul(c[1]));
        r.payloadBytes = static_cast<uint64_t>(std::stoull(c[5]));
        r.dstPort = static_cast<uint16_t>(std::stoul(c[7]));
        rows.push_back(r);
    }
    return rows;
}

class CountingUdpSink : public Application
{
  public:
    void Configure(uint16_t port)
    {
        m_port = port;
    }

    uint64_t GetRxBytes() const { return m_rxBytes; }
    double GetLastRxSeconds() const { return m_lastRx.GetSeconds(); }
    uint32_t GetRxPackets() const { return m_rxPackets; }

  private:
    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        InetSocketAddress local = InetSocketAddress(Ipv4Address::GetAny(), m_port);
        NS_ABORT_MSG_IF(m_socket->Bind(local) != 0, "Could not bind UDP sink port " << m_port);
        m_socket->SetRecvCallback(MakeCallback(&CountingUdpSink::HandleRead, this));
    }

    void StopApplication() override
    {
        if (m_socket)
        {
            m_socket->Close();
            m_socket = nullptr;
        }
    }

    void HandleRead(Ptr<Socket> socket)
    {
        Address from;
        while (Ptr<Packet> packet = socket->RecvFrom(from))
        {
            m_rxBytes += packet->GetSize();
            m_rxPackets += 1;
            m_lastRx = Simulator::Now();
        }
    }

    uint16_t m_port{};
    Ptr<Socket> m_socket;
    uint64_t m_rxBytes{};
    uint32_t m_rxPackets{};
    Time m_lastRx{Seconds(0)};
};

class RoundRobinUdpSource : public Application
{
  public:
    struct Item
    {
        uint32_t taskIndex{};
        uint64_t remaining{};
        uint64_t requested{};
        uint16_t port{};
        Ipv4Address dst;
        Ptr<Socket> socket;
    };

    void Configure(const std::vector<TrafficRow>& rows,
                   Ipv4Address dst,
                   uint32_t packetSize,
                   double startDelayS)
    {
        m_packetSize = packetSize;
        m_startDelay = Seconds(startDelayS);
        for (const auto& r : rows)
        {
            Item item;
            item.taskIndex = r.taskIndex;
            item.remaining = r.payloadBytes;
            item.requested = r.payloadBytes;
            item.port = r.dstPort;
            item.dst = dst;
            m_items.push_back(item);
        }
    }

  private:
    void StartApplication() override
    {
        for (auto& item : m_items)
        {
            item.socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
            item.socket->Bind();
            item.socket->Connect(InetSocketAddress(item.dst, item.port));
        }
        m_event = Simulator::Schedule(m_startDelay, &RoundRobinUdpSource::SendRound, this);
    }

    void StopApplication() override
    {
        if (m_event.IsPending())
        {
            Simulator::Cancel(m_event);
        }
        for (auto& item : m_items)
        {
            if (item.socket)
            {
                item.socket->Close();
                item.socket = nullptr;
            }
        }
    }

    void SendRound()
    {
        bool anyRemaining = false;
        for (auto& item : m_items)
        {
            if (item.remaining == 0) continue;
            const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(m_packetSize, item.remaining));
            const int sent = item.socket->Send(Create<Packet>(n));
            NS_ABORT_MSG_IF(sent < 0, "UDP Send failed");
            item.remaining -= static_cast<uint64_t>(sent);
            anyRemaining = anyRemaining || (item.remaining > 0);
        }
        if (anyRemaining)
        {


            m_event = Simulator::Schedule(NanoSeconds(1), &RoundRobinUdpSource::SendRound, this);
        }
    }

    uint32_t m_packetSize{1200};
    Time m_startDelay{Seconds(0)};
    std::vector<Item> m_items;
    EventId m_event;
};

struct SinkKey
{
    uint32_t edgeId{};
    uint32_t taskIndex{};
    bool operator<(const SinkKey& other) const
    {
        return std::tie(edgeId, taskIndex) < std::tie(other.edgeId, other.taskIndex);
    }
};

}

int main(int argc, char* argv[])
{
    std::string caseDir = ".";
    std::string output = "edge_results.csv";
    uint32_t packetSize = 1200;
    double propagationDelayUs = 1.0;

    CommandLine cmd(__FILE__);
    cmd.AddValue("caseDir", "Exported case directory containing edges.csv and traffic.csv", caseDir);
    cmd.AddValue("output", "Output edge-results CSV path", output);
    cmd.AddValue("packetSize", "UDP application payload bytes per packet", packetSize);
    cmd.AddValue("propagationDelayUs", "Per service-edge point-to-point propagation delay in microseconds", propagationDelayUs);
    cmd.Parse(argc, argv);

    auto edges = ReadEdges(caseDir + "/edges.csv");
    auto traffic = ReadTraffic(caseDir + "/traffic.csv");
    std::map<uint32_t, std::vector<TrafficRow>> byEdge;
    for (const auto& t : traffic)
    {
        byEdge[t.edgeId].push_back(t);
    }

    NodeContainer allNodes;
    std::map<SinkKey, Ptr<CountingUdpSink>> sinks;
    double stopTime = 1.0;

    for (const auto& e : edges)
    {
        auto it = byEdge.find(e.edgeId);
        if (it == byEdge.end()) continue;

        NodeContainer pair;
        pair.Create(2);
        allNodes.Add(pair);
        InternetStackHelper stack;
        stack.Install(pair);

        PointToPointHelper p2p;
        const uint64_t dataRateBps = static_cast<uint64_t>(std::max(1.0, e.capacityBps * 8.0));
        p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(dataRateBps)));
        p2p.SetChannelAttribute("Delay", TimeValue(MicroSeconds(propagationDelayUs)));
        p2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1000000p")));
        NetDeviceContainer dev = p2p.Install(pair);

        const uint32_t a = 1 + e.edgeId / 250;
        const uint32_t b = 1 + e.edgeId % 250;
        std::ostringstream subnet;
        subnet << "10." << a << "." << b << ".0";
        Ipv4AddressHelper addr;
        addr.SetBase(subnet.str().c_str(), "255.255.255.0");
        Ipv4InterfaceContainer iface = addr.Assign(dev);
        const Ipv4Address dst = iface.GetAddress(1);

        for (const auto& t : it->second)
        {
            Ptr<CountingUdpSink> sink = CreateObject<CountingUdpSink>();
            sink->Configure(t.dstPort);
            pair.Get(1)->AddApplication(sink);
            sink->SetStartTime(Seconds(0));
            sink->SetStopTime(Seconds(1e6));
            sinks[{e.edgeId, t.taskIndex}] = sink;
        }

        Ptr<RoundRobinUdpSource> src = CreateObject<RoundRobinUdpSource>();
        src->Configure(it->second, dst, packetSize, e.backlogS);
        pair.Get(0)->AddApplication(src);
        src->SetStartTime(Seconds(0));
        src->SetStopTime(Seconds(1e6));

        uint64_t totalBytes = 0;
        for (const auto& t : it->second) totalBytes += t.payloadBytes;
        const double serviceS = static_cast<double>(totalBytes) / std::max(e.capacityBps, 1e-15);
        stopTime = std::max(stopTime, e.backlogS + serviceS + 0.25);
    }

    Simulator::Stop(Seconds(stopTime));
    Simulator::Run();

    std::ofstream out(output);
    NS_ABORT_MSG_IF(!out, "Cannot open output " << output);
    out << "edge_id,task_index,payload_bytes,rx_payload_bytes,rx_packets,last_rx_s\n";
    out << std::setprecision(17);
    for (const auto& t : traffic)
    {
        SinkKey key{t.edgeId, t.taskIndex};
        auto it = sinks.find(key);
        NS_ABORT_MSG_IF(it == sinks.end(), "Missing sink result");
        const Ptr<CountingUdpSink>& sink = it->second;
        out << t.edgeId << ',' << t.taskIndex << ',' << t.payloadBytes << ',' << sink->GetRxBytes() << ','
            << sink->GetRxPackets() << ',' << sink->GetLastRxSeconds() << "\n";
    }
    out.close();

    Simulator::Destroy();
    std::cout << "wrote " << output << " for " << traffic.size() << " task-edge flows; stopTime=" << stopTime << " s\n";
    return 0;
}
