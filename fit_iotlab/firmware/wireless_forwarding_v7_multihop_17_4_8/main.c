#include <stdio.h>
#include <string.h>

#include "log.h"
#include "thread.h"
#include "net/gnrc/netreg.h"
#include "shell.h"
#include "net/gnrc.h"
#include "shell_commands.h"
#include "xtimer.h"
#include "panic.h"
#include "checksum/crc16_ccitt.h"
#include "harmonic_wire_protocol.h"
#define ENABLE_DEBUG (0)
#include "debug.h"

#if defined(MODULE_OD) && ENABLE_DEBUG
#include "od.h"
#define HEX_DUMP(d, l, w) od_hex_dump(d, l, w);
#else
#define HEX_DUMP(d, l, w)
#endif

#define NODE_ID_NONE ""
#define CHANNEL_NONE 0x00ffu

#define POWER_NONE 0xff01
#define PKT_SEND_OK 1
#define PKT_SEND_ERROR 0
#ifndef PKT_MAX_RECV
#define PKT_MAX_RECV 1024
#endif



#define PKT_MIN_SEND_SIZE 16

#define PKT_MAX_SEND_SIZE IEEE802154_FRAME_LEN_MAX-11
#define PKT_MAX_SEND_DELAY 100
#define RECV_QUEUE_SIZE (16)
#define MAGIC 0xCEADu

static kernel_pid_t iface = 4;

extern int _gnrc_netif_config(int argc, char **argv);

enum mode_t {
    MODE_TX,
    MODE_RX
};


static struct {
    int16_t power;
    uint16_t channel;
    char* node_id;
    uint16_t pkt_size;
    uint16_t nb_pkt;
    uint16_t delay;
    enum mode_t radio_mode;
}
conf;

uint8_t send_logger[PKT_MAX_RECV];




typedef struct {
    uint8_t lqi;
    int8_t rssi;
    uint16_t pkt_num;
    uint32_t t_us;
} recv_info_t;

typedef struct {
    char* node_id;
    int16_t power;
    uint16_t channel;
    uint16_t pkt_size;
    int nb_pkt;
    int nb_generic_error;
    int nb_magic_error;
    int nb_crc_error;
    int nb_control_error;
    recv_info_t recv[PKT_MAX_RECV];
} recv_logger_t;

recv_logger_t recv_logger;








static uint8_t harmonic_local_node_id = HARMONIC_UNUSED_NEXT_HOP;
static int harmonic_local_node_configured = 0;













typedef enum {
    HARMONIC_RX_NOT_HARMONIC = 0,
    HARMONIC_RX_DROP_PARSE = 1,
    HARMONIC_RX_DROP_UNCONFIGURED = 2,
    HARMONIC_RX_DROP_NOT_DESIGNATED = 3,
    HARMONIC_RX_ACCEPT = 4
} harmonic_rx_result_t;












#define HARMONIC_DEDUP_CAPACITY (64u)

typedef struct {
    uint16_t session_id;
    uint16_t task_id;

    uint8_t frame_type;
    uint8_t component_id;

    uint16_t sequence;

    uint8_t hop_index;
} harmonic_dedup_key_t;


typedef struct {
    uint8_t valid;
    harmonic_dedup_key_t key;
} harmonic_dedup_entry_t;


typedef struct {
    harmonic_dedup_entry_t entry[
        HARMONIC_DEDUP_CAPACITY
    ];

    unsigned int next_slot;
} harmonic_dedup_cache_t;


static harmonic_dedup_cache_t
    harmonic_relay_dedup_cache;


typedef enum {
    HARMONIC_RELAY_PREP_OK = 0,
    HARMONIC_RELAY_PREP_TERMINAL = 1,

    HARMONIC_RELAY_PREP_ERR_ARGUMENT = -1,
    HARMONIC_RELAY_PREP_ERR_SEMANTIC = -2,
    HARMONIC_RELAY_PREP_ERR_ROUTE = -3,
    HARMONIC_RELAY_PREP_ERR_SERIALIZE = -4
} harmonic_relay_prep_result_t;


static void harmonic_dedup_cache_clear(
    harmonic_dedup_cache_t *cache)
{
    if (cache == NULL) {
        return;
    }

    memset(
        cache,
        0,
        sizeof(*cache)
    );
}


static harmonic_dedup_key_t
harmonic_dedup_key_from_frame(
    const harmonic_frame_t *frame)
{
    harmonic_dedup_key_t key;

    memset(
        &key,
        0,
        sizeof(key)
    );

    if (frame != NULL) {
        key.session_id =
            frame->session_id;

        key.task_id =
            frame->task_id;

        key.frame_type =
            frame->frame_type;

        key.component_id =
            frame->component_id;

        key.sequence =
            frame->sequence;

        key.hop_index =
            frame->hop_index;
    }

    return key;
}


static int harmonic_dedup_key_equal(
    const harmonic_dedup_key_t *a,
    const harmonic_dedup_key_t *b)
{
    if (a == NULL || b == NULL) {
        return 0;
    }

    return (
        a->session_id == b->session_id
        &&
        a->task_id == b->task_id
        &&
        a->frame_type == b->frame_type
        &&
        a->component_id == b->component_id
        &&
        a->sequence == b->sequence
        &&
        a->hop_index == b->hop_index
    );
}









static int harmonic_dedup_check_and_mark(
    harmonic_dedup_cache_t *cache,
    const harmonic_frame_t *frame)
{
    harmonic_dedup_key_t key;

    unsigned int i;
    unsigned int slot;

    if (cache == NULL || frame == NULL) {
        return 1;
    }

    key =
        harmonic_dedup_key_from_frame(
            frame
        );

    for (
        i = 0;
        i < HARMONIC_DEDUP_CAPACITY;
        i++
    ) {
        if (
            cache->entry[i].valid
            &&
            harmonic_dedup_key_equal(
                &cache->entry[i].key,
                &key
            )
        ) {
            return 1;
        }
    }

    slot =
        cache->next_slot;

    cache->entry[slot].valid = 1u;
    cache->entry[slot].key = key;

    cache->next_slot =
        (
            slot + 1u
        )
        %
        HARMONIC_DEDUP_CAPACITY;

    return 0;
}






















static harmonic_relay_prep_result_t
harmonic_relay_prepare(
    const harmonic_frame_t *received,
    harmonic_frame_t *outgoing,
    uint8_t raw_out[
        HARMONIC_FRAME_BYTES
    ],
    int *protocol_status)
{
    unsigned int i;
    int status;

    if (
        received == NULL
        ||
        outgoing == NULL
        ||
        raw_out == NULL
        ||
        protocol_status == NULL
    ) {
        return HARMONIC_RELAY_PREP_ERR_ARGUMENT;
    }

    *protocol_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    status =
        harmonic_frame_semantic_validate(
            received
        );

    *protocol_status = status;

    if (status != HARMONIC_PROTO_OK) {
        return HARMONIC_RELAY_PREP_ERR_SEMANTIC;
    }




    for (
        i = 0;
        i < received->hop_count;
        i++
    ) {
        if (
            received->next_hop[i]
            == HARMONIC_UNUSED_NEXT_HOP
        ) {
            return HARMONIC_RELAY_PREP_ERR_ROUTE;
        }
    }




    if (
        ((unsigned int)received->hop_index + 1u)
        >=
        (unsigned int)received->hop_count
    ) {
        *protocol_status =
            HARMONIC_PROTO_OK;

        return HARMONIC_RELAY_PREP_TERMINAL;
    }







    *outgoing = *received;

    outgoing->hop_index =
        (uint8_t)(
            received->hop_index + 1u
        );

    status =
        harmonic_frame_serialize(
            outgoing,
            raw_out
        );

    *protocol_status = status;

    if (status != HARMONIC_PROTO_OK) {
        return HARMONIC_RELAY_PREP_ERR_SERIALIZE;
    }

    return HARMONIC_RELAY_PREP_OK;
}



















static int harmonic_broadcast_send_raw(
    const uint8_t raw[
        HARMONIC_FRAME_BYTES
    ])
{
    uint8_t addr[
        GNRC_NETIF_L2ADDR_MAXLEN
    ] = {0};

    gnrc_pktsnip_t *pkt;
    gnrc_pktsnip_t *hdr;

    gnrc_netif_hdr_t *nethdr;

    uint8_t flags = 0x00u;

    if (raw == NULL) {
        return 1;
    }

    flags |=
        GNRC_NETIF_HDR_FLAGS_BROADCAST;

    pkt =
        gnrc_pktbuf_add(
            NULL,
            raw,
            HARMONIC_FRAME_BYTES,
            GNRC_NETTYPE_UNDEF
        );

    if (pkt == NULL) {
        LOG_ERROR(
            "harmonic gnrc_pktbuf_add failed\n"
        );

        return 1;
    }

    hdr =
        gnrc_netif_hdr_build(
            NULL,
            0,
            addr,
            0
        );

    if (hdr == NULL) {
        LOG_ERROR(
            "harmonic gnrc_netif_hdr_build failed\n"
        );

        gnrc_pktbuf_release(pkt);

        return 1;
    }

    LL_PREPEND(
        pkt,
        hdr
    );

    nethdr =
        (gnrc_netif_hdr_t *)hdr->data;

    nethdr->flags = flags;





    if (
        gnrc_netapi_send(
            iface,
            pkt
        )
        < 1
    ) {
        LOG_ERROR(
            "harmonic gnrc_netapi_send failed\n"
        );

        gnrc_pktbuf_release(pkt);

        return 1;
    }

    return 0;
}


static int harmonic_is_candidate_frame(
    const uint8_t *raw,
    unsigned int size)
{
    if (raw == NULL || size < 2u) {
        return 0;
    }

    return (
        harmonic_get_u16_le(
            &raw[HOFF_MAGIC]
        )
        == HARMONIC_MAGIC
    );
}


static harmonic_rx_result_t harmonic_rx_classify(
    const uint8_t *raw,
    unsigned int size,
    int node_configured,
    uint8_t local_node_id,
    harmonic_frame_t *frame,
    int *parse_status)
{
    uint8_t expected_next;

    if (
        frame == NULL
        ||
        parse_status == NULL
    ) {
        return HARMONIC_RX_DROP_PARSE;
    }

    *parse_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    if (!harmonic_is_candidate_frame(raw, size)) {
        return HARMONIC_RX_NOT_HARMONIC;
    }

    *parse_status =
        harmonic_frame_parse(
            raw,
            size,
            frame
        );

    if (*parse_status != HARMONIC_PROTO_OK) {
        return HARMONIC_RX_DROP_PARSE;
    }







    expected_next =
        frame->next_hop[
            frame->hop_index
        ];

    if (!node_configured) {
        return HARMONIC_RX_DROP_UNCONFIGURED;
    }

    if (local_node_id != expected_next) {
        return HARMONIC_RX_DROP_NOT_DESIGNATED;
    }

    return HARMONIC_RX_ACCEPT;
}


static harmonic_rx_result_t harmonic_rx_handle(
    const uint8_t *raw,
    unsigned int size,
    int8_t rssi,
    uint8_t lqi)
{
    harmonic_frame_t frame;
    harmonic_rx_result_t result;

    int parse_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    uint32_t t_us =
        xtimer_now_usec();

    uint8_t expected_next =
        HARMONIC_UNUSED_NEXT_HOP;

    result =
        harmonic_rx_classify(
            raw,
            size,
            harmonic_local_node_configured,
            harmonic_local_node_id,
            &frame,
            &parse_status
        );

    if (result == HARMONIC_RX_NOT_HARMONIC) {
        return result;
    }

    if (result == HARMONIC_RX_DROP_PARSE) {
        printf(
            "{\"harmonic_rx\":\"drop\","
            "\"reason\":\"parse\","
            "\"status\":%d,"
            "\"size\":%u,"
            "\"rssi\":%d,"
            "\"lqi\":%u,"
            "\"t_us\":%lu}\n",
            parse_status,
            size,
            (int)rssi,
            (unsigned int)lqi,
            (unsigned long)t_us
        );

        return result;
    }

    expected_next =
        frame.next_hop[
            frame.hop_index
        ];

    if (result == HARMONIC_RX_DROP_UNCONFIGURED) {
        printf(
            "{\"harmonic_rx\":\"drop\","
            "\"reason\":\"unconfigured\","
            "\"session\":%u,"
            "\"task\":%u,"
            "\"type\":%u,"
            "\"component\":%u,"
            "\"sequence\":%u,"
            "\"hop_index\":%u,"
            "\"hop_count\":%u,"
            "\"expected_next\":%u,"
            "\"rssi\":%d,"
            "\"lqi\":%u,"
            "\"t_us\":%lu}\n",
            (unsigned int)frame.session_id,
            (unsigned int)frame.task_id,
            (unsigned int)frame.frame_type,
            (unsigned int)frame.component_id,
            (unsigned int)frame.sequence,
            (unsigned int)frame.hop_index,
            (unsigned int)frame.hop_count,
            (unsigned int)expected_next,
            (int)rssi,
            (unsigned int)lqi,
            (unsigned long)t_us
        );

        return result;
    }

    if (result == HARMONIC_RX_DROP_NOT_DESIGNATED) {
        printf(
            "{\"harmonic_rx\":\"drop\","
            "\"reason\":\"not_designated\","
            "\"session\":%u,"
            "\"task\":%u,"
            "\"type\":%u,"
            "\"component\":%u,"
            "\"sequence\":%u,"
            "\"hop_index\":%u,"
            "\"hop_count\":%u,"
            "\"expected_next\":%u,"
            "\"local\":%u,"
            "\"rssi\":%d,"
            "\"lqi\":%u,"
            "\"t_us\":%lu}\n",
            (unsigned int)frame.session_id,
            (unsigned int)frame.task_id,
            (unsigned int)frame.frame_type,
            (unsigned int)frame.component_id,
            (unsigned int)frame.sequence,
            (unsigned int)frame.hop_index,
            (unsigned int)frame.hop_count,
            (unsigned int)expected_next,
            (unsigned int)harmonic_local_node_id,
            (int)rssi,
            (unsigned int)lqi,
            (unsigned long)t_us
        );

        return result;
    }











    {
        harmonic_frame_t outgoing;

        uint8_t raw_out[
            HARMONIC_FRAME_BYTES
        ];

        harmonic_relay_prep_result_t
            prep_result;

        int protocol_status =
            HARMONIC_PROTO_ERR_ARGUMENT;

        int duplicate;
        int tx_status;

        uint8_t next_receiver =
            HARMONIC_UNUSED_NEXT_HOP;

        uint32_t action_t_us;

        duplicate =
            harmonic_dedup_check_and_mark(
                &harmonic_relay_dedup_cache,
                &frame
            );

        if (duplicate) {
            printf(
                "{\"harmonic_rx\":\"drop\","
                "\"reason\":\"duplicate\","
                "\"session\":%u,"
                "\"task\":%u,"
                "\"type\":%u,"
                "\"component\":%u,"
                "\"sequence\":%u,"
                "\"hop_index\":%u,"
                "\"hop_count\":%u,"
                "\"local\":%u,"
                "\"rssi\":%d,"
                "\"lqi\":%u,"
                "\"t_us\":%lu}\n",
                (unsigned int)frame.session_id,
                (unsigned int)frame.task_id,
                (unsigned int)frame.frame_type,
                (unsigned int)frame.component_id,
                (unsigned int)frame.sequence,
                (unsigned int)frame.hop_index,
                (unsigned int)frame.hop_count,
                (unsigned int)harmonic_local_node_id,
                (int)rssi,
                (unsigned int)lqi,
                (unsigned long)t_us
            );

            return result;
        }

        prep_result =
            harmonic_relay_prepare(
                &frame,
                &outgoing,
                raw_out,
                &protocol_status
            );

        if (
            prep_result
            ==
            HARMONIC_RELAY_PREP_TERMINAL
        ) {
            action_t_us =
                xtimer_now_usec();

            printf(
                "{\"harmonic_rx\":\"deliver\","
                "\"terminal\":true,"
                "\"relay\":false,"
                "\"session\":%u,"
                "\"task\":%u,"
                "\"type\":%u,"
                "\"component\":%u,"
                "\"sequence\":%u,"
                "\"packet_count\":%u,"
                "\"hop_index\":%u,"
                "\"hop_count\":%u,"
                "\"route_start\":%u,"
                "\"route_end\":%u,"
                "\"local\":%u,"
                "\"useful_len\":%u,"
                "\"rssi\":%d,"
                "\"lqi\":%u,"
                "\"rx_t_us\":%lu,"
                "\"action_t_us\":%lu}\n",
                (unsigned int)frame.session_id,
                (unsigned int)frame.task_id,
                (unsigned int)frame.frame_type,
                (unsigned int)frame.component_id,
                (unsigned int)frame.sequence,
                (unsigned int)frame.packet_count,
                (unsigned int)frame.hop_index,
                (unsigned int)frame.hop_count,
                (unsigned int)frame.route_start,
                (unsigned int)frame.route_end,
                (unsigned int)harmonic_local_node_id,
                (unsigned int)frame.useful_len,
                (int)rssi,
                (unsigned int)lqi,
                (unsigned long)t_us,
                (unsigned long)action_t_us
            );

            return result;
        }

        if (
            prep_result
            !=
            HARMONIC_RELAY_PREP_OK
        ) {
            printf(
                "{\"harmonic_rx\":\"drop\","
                "\"reason\":\"relay_prepare\","
                "\"relay_result\":%d,"
                "\"protocol_status\":%d,"
                "\"session\":%u,"
                "\"task\":%u,"
                "\"type\":%u,"
                "\"component\":%u,"
                "\"sequence\":%u,"
                "\"hop_index\":%u,"
                "\"hop_count\":%u,"
                "\"local\":%u,"
                "\"t_us\":%lu}\n",
                (int)prep_result,
                protocol_status,
                (unsigned int)frame.session_id,
                (unsigned int)frame.task_id,
                (unsigned int)frame.frame_type,
                (unsigned int)frame.component_id,
                (unsigned int)frame.sequence,
                (unsigned int)frame.hop_index,
                (unsigned int)frame.hop_count,
                (unsigned int)harmonic_local_node_id,
                (unsigned long)t_us
            );

            return result;
        }





        next_receiver =
            outgoing.next_hop[
                outgoing.hop_index
            ];

        tx_status =
            harmonic_broadcast_send_raw(
                raw_out
            );

        action_t_us =
            xtimer_now_usec();

        if (tx_status != 0) {
            printf(
                "{\"harmonic_rx\":\"relay_tx\","
                "\"ok\":false,"
                "\"broadcast\":true,"
                "\"retry\":false,"
                "\"session\":%u,"
                "\"task\":%u,"
                "\"type\":%u,"
                "\"component\":%u,"
                "\"sequence\":%u,"
                "\"packet_count\":%u,"
                "\"rx_hop_index\":%u,"
                "\"tx_hop_index\":%u,"
                "\"hop_count\":%u,"
                "\"from\":%u,"
                "\"to\":%u,"
                "\"route_end\":%u,"
                "\"useful_len\":%u,"
                "\"rx_t_us\":%lu,"
                "\"tx_done_t_us\":%lu}\n",
                (unsigned int)frame.session_id,
                (unsigned int)frame.task_id,
                (unsigned int)frame.frame_type,
                (unsigned int)frame.component_id,
                (unsigned int)frame.sequence,
                (unsigned int)frame.packet_count,
                (unsigned int)frame.hop_index,
                (unsigned int)outgoing.hop_index,
                (unsigned int)outgoing.hop_count,
                (unsigned int)harmonic_local_node_id,
                (unsigned int)next_receiver,
                (unsigned int)outgoing.route_end,
                (unsigned int)outgoing.useful_len,
                (unsigned long)t_us,
                (unsigned long)action_t_us
            );





            return result;
        }

        printf(
            "{\"harmonic_rx\":\"relay_tx\","
            "\"ok\":true,"
            "\"broadcast\":true,"
            "\"retry\":false,"
            "\"session\":%u,"
            "\"task\":%u,"
            "\"type\":%u,"
            "\"component\":%u,"
            "\"sequence\":%u,"
            "\"packet_count\":%u,"
            "\"rx_hop_index\":%u,"
            "\"tx_hop_index\":%u,"
            "\"hop_count\":%u,"
            "\"from\":%u,"
            "\"to\":%u,"
            "\"route_end\":%u,"
            "\"useful_len\":%u,"
            "\"rssi\":%d,"
            "\"lqi\":%u,"
            "\"rx_t_us\":%lu,"
            "\"tx_done_t_us\":%lu}\n",
            (unsigned int)frame.session_id,
            (unsigned int)frame.task_id,
            (unsigned int)frame.frame_type,
            (unsigned int)frame.component_id,
            (unsigned int)frame.sequence,
            (unsigned int)frame.packet_count,
            (unsigned int)frame.hop_index,
            (unsigned int)outgoing.hop_index,
            (unsigned int)outgoing.hop_count,
            (unsigned int)harmonic_local_node_id,
            (unsigned int)next_receiver,
            (unsigned int)outgoing.route_end,
            (unsigned int)outgoing.useful_len,
            (int)rssi,
            (unsigned int)lqi,
            (unsigned long)t_us,
            (unsigned long)action_t_us
        );
    }

    return result;
}

static void recv_logger_init(recv_logger_t* self)
{
    self->node_id = NODE_ID_NONE;
    self->channel = CHANNEL_NONE;
    self->power = POWER_NONE;
    self->nb_pkt = 0;
    self->nb_generic_error = 0;
    self->nb_magic_error = 0;
    self->nb_crc_error = 0;
    self->nb_control_error = 0;
}

static uint16_t get_crc(uint8_t* data, unsigned int size)
{
    return crc16_ccitt_calc(data, size);
}

static void recv_logger_show(recv_logger_t* self)
{
    printf("{\"nb_pkt\":%i,\"nb_generic_error\":%i,\"nb_magic_error\":%i,"
	       "\"nb_crc_error\":%i,\"nb_control_error\":%i,\"power\":%i,"
	       "\"channel\":%i,\"node_id\":\"%s\",\"recv\":[",
	       self->nb_pkt, self->nb_generic_error, self->nb_magic_error,
	       self->nb_crc_error, self->nb_control_error, self->power,
           self->channel, self->node_id);
    int i;
    for (i=0; i<self->nb_pkt; i++) {
        if (i > 0)
            printf(",");
        recv_info_t* recv_info = &self->recv[i];
        printf("{\"pkt_num\":%i,\"rssi\":%d,\"lqi\":%i,\"t_us\":%lu}",
              recv_info->pkt_num, recv_info->rssi, recv_info->lqi, (unsigned long)recv_info->t_us);
    }
    printf("]}\n");
}

static void send_logger_show(int nb_pkt, int nb_error, char* node_id,
                             int16_t power, uint16_t channel,
                             uint32_t elapsed_us)
{
    printf("{\"nb_pkt\":%u,\"nb_error\":%u,\"node_id\":\"%s\",\"power\":%i,"
           "\"channel\":%i,\"elapsed_us\":%lu,\"send\":[",
           nb_pkt, nb_error, node_id, power, channel, (unsigned long)elapsed_us);
    int i;
    for (i=0; i<nb_pkt; i++) {
        if (i > 0)
            printf(",");
        printf("{\"pkt_num\":%i,\"pkt_send\":%i}", i, send_logger[i]);
    }
    printf("]}\n");
}

int send_one_packet(int num)
{
    uint8_t addr[GNRC_NETIF_L2ADDR_MAXLEN];
    gnrc_pktsnip_t *pkt, *hdr;
    gnrc_netif_hdr_t *nethdr;
    uint8_t flags = 0x00;


    uint8_t raw_data[PKT_MAX_SEND_SIZE];
    uint8_t* data = raw_data;

    memset(data, num, conf.pkt_size);

    uint16_t magic = MAGIC;
    memcpy(data, &magic, sizeof(magic));
    data += sizeof(uint16_t);

    uint16_t crc = 0;
    uint8_t* crc_data = data;
    memcpy(data, &crc, sizeof(crc));
    data += sizeof(uint16_t);

    uint16_t node_id_length = strlen(conf.node_id);
    memcpy(data, &node_id_length, sizeof(node_id_length));
    data += sizeof(node_id_length);

    memcpy(data, conf.node_id, node_id_length);
    data[node_id_length] = '\0';
    data += node_id_length + 1;

    uint16_t pkt_num = num;
    memcpy(data, &pkt_num, sizeof(pkt_num));
    data += sizeof(pkt_num);

    int16_t power = conf.power;
    memcpy(data, &power, sizeof(power));
    data += sizeof(power);

    uint16_t channel = conf.channel;
    memcpy(data, &channel, sizeof(channel));
    data += sizeof(channel);

    *data = conf.pkt_size;

    crc = get_crc(raw_data, conf.pkt_size);
    memcpy(crc_data, &crc, sizeof(crc));
    DEBUG("Sended packet:\n");
    HEX_DUMP(raw_data, conf.pkt_size, OD_WIDTH_DEFAULT);


    flags |= GNRC_NETIF_HDR_FLAGS_BROADCAST;


    pkt = gnrc_pktbuf_add(NULL, raw_data, conf.pkt_size,
                          GNRC_NETTYPE_UNDEF);
    if (pkt == NULL) {
        LOG_ERROR("gnrc_pktbuf_add failed\n");
        return 1;
    }
    hdr = gnrc_netif_hdr_build(NULL, 0, addr, 0);
    if (hdr == NULL) {
        LOG_ERROR("gnrc_netif_hdr_build failed\n");
        gnrc_pktbuf_release(pkt);
        return 1;
    }
    LL_PREPEND(pkt, hdr);
    nethdr = (gnrc_netif_hdr_t *)hdr->data;
    nethdr->flags = flags;

    if (gnrc_netapi_send(iface, pkt) < 1) {
        LOG_ERROR("gnrc_netapi_send failed\n");
        gnrc_pktbuf_release(pkt);
        send_logger[num] = PKT_SEND_ERROR;
        return 1;
    }
    send_logger[num] = PKT_SEND_OK;
    return 0;
}


static void send_packets(void)
{
    recv_logger_init(&recv_logger);

    conf.radio_mode = MODE_TX;

    int failure_count = 0;
    int i;
    uint32_t start_us = xtimer_now_usec();
    for (i = 0; i < conf.nb_pkt; i++) {
        if (send_one_packet(i))
            failure_count++;
        xtimer_usleep(1000 * conf.delay);
    }
    uint32_t elapsed_us = xtimer_now_usec() - start_us;

    conf.radio_mode = MODE_RX;
    send_logger_show(conf.nb_pkt, failure_count, conf.node_id,
                     conf.power, conf.channel, elapsed_us);
}

char node_id[32];

static void recv_logger_add(recv_logger_t* self,
			    uint8_t* data, int size, int8_t rssi, uint8_t lqi)
{
    DEBUG("Payload size: %i\n", size);

    if (size <= 16) {
        self->nb_generic_error++;
        return;
    }
    uint8_t* raw_data = data;
    uint16_t magic;
    memcpy(&magic, data, sizeof(magic));
    if (magic != MAGIC) {
        self->nb_magic_error ++;
        return;
    }
    data += sizeof(magic);
    uint16_t crc;
    memcpy(&crc, data, sizeof(crc));
    memset(data, 0, sizeof(crc));
    uint16_t crc_data = get_crc(raw_data, size);

    if (crc_data != crc) {
        self->nb_crc_error ++;
        return;
    }
    data += sizeof(crc_data);
    uint16_t node_id_length;
    memcpy(&node_id_length, data, sizeof(node_id_length));
    data += sizeof(node_id_length);
    memcpy(&node_id, data, node_id_length);
    node_id[node_id_length] = '\0';
    data += node_id_length + 1;
    DEBUG("Node id: %s\n", node_id);
    uint16_t pkt_num;
    memcpy(&pkt_num, data, sizeof(pkt_num));
    data += sizeof(pkt_num);
    DEBUG("Packet num: %i\n", pkt_num);

    int16_t power;
    memcpy(&power, data, sizeof(power));
    data += sizeof(power);
    DEBUG("Radio power: %i\n", power);

    uint16_t channel;
    memcpy(&channel, data, sizeof(channel));
    data += sizeof(channel);
    DEBUG("Radio channel: %i\n", channel);


    uint8_t pkt_size = *data;
    DEBUG("packet size: %i\n", pkt_size);
    if (pkt_size != size) {
        self->nb_control_error ++;
        return;
    }

    if (strcmp(self->node_id,NODE_ID_NONE) != 0) {

        if (strcmp(self->node_id, node_id) != 0) {
            self->nb_control_error ++;
            return;
        }
    } else {
        self->node_id = node_id;
        self->pkt_size = pkt_size;
        self->power = power;
        self->channel = channel;
    }


    if ((self->pkt_size != pkt_size) ||
        (self->channel != channel) ||
        (self->power != power)) {
        self->nb_control_error ++;
        return;
    }

    recv_info_t* recv_info = &self->recv[self->nb_pkt];
    recv_info->pkt_num = pkt_num;
    recv_info->rssi = rssi;
    recv_info->lqi = lqi;
    recv_info->t_us = xtimer_now_usec();
    self->nb_pkt++;
}


int send_pkt_cmd(int argc, char **argv)
{
    if (argc != 5) {
        printf("Usage: %s <str:node_id> <int:pkt_size> <int:nb_pkt> <int:delay_ms>\n", argv[0]);
        return 1;
    }
    conf.node_id = argv[1];

    int ret = sscanf(argv[2], "%"SCNu16, &conf.pkt_size) +
    sscanf(argv[3], "%"SCNu16, &conf.nb_pkt) +
    sscanf(argv[4], "%"SCNu16, &conf.delay);

    if ((ret == 3) && (strcmp(conf.node_id, NODE_ID_NONE) != 0)) {
        if (conf.pkt_size < PKT_MIN_SEND_SIZE ||
            conf.pkt_size > PKT_MAX_SEND_SIZE) {
             printf("Invalid packet size (%i<size<%i)\n",
                    PKT_MIN_SEND_SIZE,
                    PKT_MAX_SEND_SIZE);
            return 1;
        }
        if (conf.nb_pkt < 1 || conf.nb_pkt > PKT_MAX_RECV) {
            printf("Invalid number of packets (0<nb_pkt<=%i)\n",
                   PKT_MAX_RECV);
            return 1;
        }
        if (conf.delay < 1 || conf.delay > PKT_MAX_SEND_DELAY) {
            printf("Invalid delay (1<=delay<%i)\n",
                   PKT_MAX_SEND_DELAY);
            return 1;
        }
        send_packets();
        return 0;
    }
    return 1;
}

int show_cmd(int argc, char **argv)
{
    if (argc >1) {
        printf("Usage: %s\n", argv[0]);
        return 1;
    }
    recv_logger_show(&recv_logger);
    printf("{\"ack\":\"show\"}\n");
    return 0;
}

int clear_cmd(int argc, char **argv)
{
    if (argc >1) {
        printf("Usage: %s\n", argv[0]);
        return 1;
    }
    recv_logger_init(&recv_logger);
    printf("{\"ack\":\"clear\"}\n");
    return 0;
}

int ifconfig_cmd(char* radio_cmd, int argc, char **argv)
{
    if (argc < 2) {
        printf("Usage: %s <int:%s>\n", argv[0], radio_cmd);
        return 1;
    }
    if (strcmp(radio_cmd, "power") == 0) {
        sscanf(argv[1], "%"SCNd16, &conf.power);
    } else {
        sscanf(argv[1], "%"SCNu16, &conf.channel);
    }
    char iface_cmd[10];
    snprintf(iface_cmd, 10, "%hu", iface);
    char * ifconfig_argv[5] = {
        [0] = "ifconfig",
        [1] = iface_cmd,
        [2] = "set",
        [3] = radio_cmd,
        [4] = argv[1]
    };
    _gnrc_netif_config(5, ifconfig_argv);
    printf("{\"ack\":\"%s\"}\n", radio_cmd);
    return 0;
}

int set_channel_cmd(int argc, char **argv)
{

    return ifconfig_cmd("channel", argc, argv);
}

int set_power_cmd(int argc, char **argv)
{


    return ifconfig_cmd("power", argc, argv);
}













static int harmonic_node_cmd(
    int argc,
    char **argv)
{
    unsigned int value;

    if (argc == 1) {
        if (harmonic_local_node_configured) {
            printf(
                "{\"node_configured\":true,"
                "\"node_id\":%u}\n",
                (unsigned int)harmonic_local_node_id
            );
        }
        else {
            printf(
                "{\"node_configured\":false,"
                "\"node_id\":null}\n"
            );
        }

        return 0;
    }

    if (argc != 2) {
        printf(
            "Usage: %s [0..254]\n",
            argv[0]
        );

        return 1;
    }

    if (
        sscanf(
            argv[1],
            "%u",
            &value
        )
        != 1
    ) {
        printf(
            "{\"ack\":\"node\","
            "\"ok\":false,"
            "\"reason\":\"parse\"}\n"
        );

        return 1;
    }

    if (
        value
        >= HARMONIC_UNUSED_NEXT_HOP
    ) {
        printf(
            "{\"ack\":\"node\","
            "\"ok\":false,"
            "\"reason\":\"range\"}\n"
        );

        return 1;
    }

    harmonic_local_node_id =
        (uint8_t)value;

    harmonic_local_node_configured =
        1;

    printf(
        "{\"ack\":\"node\","
        "\"ok\":true,"
        "\"node_id\":%u}\n",
        value
    );

    return 0;
}


static int harmonic_proto_test_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t tx;
    harmonic_frame_t rx;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    uint8_t corrupt[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int i;

    int status;
    int corrupt_status;

    (void)argv;

    if (argc != 1) {
        printf(
            "Usage: proto_test\n"
        );

        return 1;
    }

    memset(
        &tx,
        0,
        sizeof(tx)
    );

    tx.protocol_version =
        HARMONIC_PROTOCOL_VERSION;

    tx.frame_type =
        HARMONIC_FRAME_TYPE_PATH;

    tx.session_id = 0x1234u;
    tx.task_id = 17u;

    tx.component_id = 2u;

    tx.hop_index = 0u;
    tx.hop_count = 2u;

    tx.useful_len = 5u;

    tx.sequence = 0u;
    tx.packet_count = 1u;

    tx.route_start = 1u;
    tx.route_end = 4u;

    for (
        i = 0;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        tx.next_hop[i] =
            HARMONIC_UNUSED_NEXT_HOP;
    }

    tx.next_hop[0] = 3u;
    tx.next_hop[1] = 4u;

    tx.application[0] = 0x11u;
    tx.application[1] = 0x22u;
    tx.application[2] = 0x33u;
    tx.application[3] = 0x44u;
    tx.application[4] = 0x55u;

    status = harmonic_frame_serialize(
        &tx,
        raw
    );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"protocol_selftest\":\"FAIL\","
            "\"stage\":\"serialize\","
            "\"status\":%d}\n",
            status
        );

        return 1;
    }

    status = harmonic_frame_parse(
        raw,
        HARMONIC_FRAME_BYTES,
        &rx
    );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"protocol_selftest\":\"FAIL\","
            "\"stage\":\"parse\","
            "\"status\":%d}\n",
            status
        );

        return 1;
    }

    if (
        rx.protocol_version
            != tx.protocol_version
        ||
        rx.frame_type
            != tx.frame_type
        ||
        rx.session_id
            != tx.session_id
        ||
        rx.task_id
            != tx.task_id
        ||
        rx.component_id
            != tx.component_id
        ||
        rx.hop_index
            != tx.hop_index
        ||
        rx.hop_count
            != tx.hop_count
        ||
        rx.useful_len
            != tx.useful_len
        ||
        rx.sequence
            != tx.sequence
        ||
        rx.packet_count
            != tx.packet_count
        ||
        rx.route_start
            != tx.route_start
        ||
        rx.route_end
            != tx.route_end
        ||
        memcmp(
            rx.next_hop,
            tx.next_hop,
            HARMONIC_MAX_ROUTE_HOPS
        )
            != 0
        ||
        memcmp(
            rx.application,
            tx.application,
            tx.useful_len
        )
            != 0
    ) {
        printf(
            "{\"protocol_selftest\":\"FAIL\","
            "\"stage\":\"roundtrip\"}\n"
        );

        return 1;
    }





    memcpy(
        corrupt,
        raw,
        HARMONIC_FRAME_BYTES
    );

    corrupt[
        HOFF_APPLICATION
    ] ^= 0x01u;

    corrupt_status =
        harmonic_frame_parse(
            corrupt,
            HARMONIC_FRAME_BYTES,
            &rx
        );

    if (
        corrupt_status
        != HARMONIC_PROTO_ERR_CRC
    ) {
        printf(
            "{\"protocol_selftest\":\"FAIL\","
            "\"stage\":\"crc_negative\","
            "\"status\":%d}\n",
            corrupt_status
        );

        return 1;
    }

    printf(
        "{\"protocol_selftest\":\"PASS\","
        "\"frame_bytes\":%u,"
        "\"header_bytes\":%u,"
        "\"app_bytes\":%u,"
        "\"crc_negative\":\"PASS\"}\n",
        (unsigned int)HARMONIC_FRAME_BYTES,
        (unsigned int)HARMONIC_HEADER_BYTES,
        (unsigned int)HARMONIC_APP_BYTES
    );

    return 0;
}



static int harmonic_rx_gate_test_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t tx;
    harmonic_frame_t rx;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    uint8_t corrupt[
        HARMONIC_FRAME_BYTES
    ];

    uint8_t nonharmonic[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int i;

    int status;
    int parse_status;

    harmonic_rx_result_t accept_result;
    harmonic_rx_result_t wrong_result;
    harmonic_rx_result_t unconfigured_result;
    harmonic_rx_result_t crc_result;
    harmonic_rx_result_t passthrough_result;

    (void)argv;

    if (argc != 1) {
        printf(
            "Usage: rx_gate_test\n"
        );

        return 1;
    }

    memset(
        &tx,
        0,
        sizeof(tx)
    );

    tx.protocol_version =
        HARMONIC_PROTOCOL_VERSION;

    tx.frame_type =
        HARMONIC_FRAME_TYPE_PATH;

    tx.session_id = 101u;
    tx.task_id = 202u;
    tx.component_id = 3u;

    tx.hop_index = 0u;
    tx.hop_count = 2u;

    tx.useful_len = 4u;

    tx.sequence = 0u;
    tx.packet_count = 1u;

    tx.route_start = 1u;
    tx.route_end = 4u;

    for (
        i = 0;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        tx.next_hop[i] =
            HARMONIC_UNUSED_NEXT_HOP;
    }

    tx.next_hop[0] = 3u;
    tx.next_hop[1] = 4u;

    tx.application[0] = 0x11u;
    tx.application[1] = 0x22u;
    tx.application[2] = 0x33u;
    tx.application[3] = 0x44u;

    status =
        harmonic_frame_serialize(
            &tx,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"rx_gate_selftest\":\"FAIL\","
            "\"reason\":\"serialize\","
            "\"status\":%d}\n",
            status
        );

        return 1;
    }

    parse_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    accept_result =
        harmonic_rx_classify(
            raw,
            HARMONIC_FRAME_BYTES,
            1,
            3u,
            &rx,
            &parse_status
        );

    parse_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    wrong_result =
        harmonic_rx_classify(
            raw,
            HARMONIC_FRAME_BYTES,
            1,
            7u,
            &rx,
            &parse_status
        );

    parse_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    unconfigured_result =
        harmonic_rx_classify(
            raw,
            HARMONIC_FRAME_BYTES,
            0,
            HARMONIC_UNUSED_NEXT_HOP,
            &rx,
            &parse_status
        );

    memcpy(
        corrupt,
        raw,
        HARMONIC_FRAME_BYTES
    );

    corrupt[
        HOFF_APPLICATION
    ] ^= 0x01u;

    parse_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    crc_result =
        harmonic_rx_classify(
            corrupt,
            HARMONIC_FRAME_BYTES,
            1,
            3u,
            &rx,
            &parse_status
        );

    if (
        crc_result
        != HARMONIC_RX_DROP_PARSE
        ||
        parse_status
        != HARMONIC_PROTO_ERR_CRC
    ) {
        printf(
            "{\"rx_gate_selftest\":\"FAIL\","
            "\"reason\":\"crc_negative\","
            "\"result\":%d,"
            "\"status\":%d}\n",
            (int)crc_result,
            parse_status
        );

        return 1;
    }

    memset(
        nonharmonic,
        0,
        sizeof(nonharmonic)
    );

    parse_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    passthrough_result =
        harmonic_rx_classify(
            nonharmonic,
            HARMONIC_FRAME_BYTES,
            1,
            3u,
            &rx,
            &parse_status
        );

    if (
        accept_result != HARMONIC_RX_ACCEPT
        ||
        wrong_result != HARMONIC_RX_DROP_NOT_DESIGNATED
        ||
        unconfigured_result != HARMONIC_RX_DROP_UNCONFIGURED
        ||
        passthrough_result != HARMONIC_RX_NOT_HARMONIC
    ) {
        printf(
            "{\"rx_gate_selftest\":\"FAIL\","
            "\"accept\":%d,"
            "\"wrong\":%d,"
            "\"unconfigured\":%d,"
            "\"passthrough\":%d}\n",
            (int)accept_result,
            (int)wrong_result,
            (int)unconfigured_result,
            (int)passthrough_result
        );

        return 1;
    }

    printf(
        "{\"rx_gate_selftest\":\"PASS\","
        "\"designated_accept\":\"PASS\","
        "\"not_designated_drop\":\"PASS\","
        "\"unconfigured_drop\":\"PASS\","
        "\"crc_drop\":\"PASS\","
        "\"nonharmonic_passthrough\":\"PASS\","
        "\"relay\":false}\n"
    );

    return 0;
}



static int harmonic_relay_core_test_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t input;
    harmonic_frame_t input_before;
    harmonic_frame_t outgoing;
    harmonic_frame_t parsed_outgoing;
    harmonic_frame_t terminal;

    uint8_t raw_out[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int i;

    int protocol_status;
    int parse_status;

    int dedup_first;
    int dedup_second;
    int dedup_next_hop;

    harmonic_relay_prep_result_t prep_result;
    harmonic_relay_prep_result_t terminal_result;

    (void)argv;

    if (argc != 1) {
        printf(
            "Usage: relay_core_test\n"
        );

        return 1;
    }

    memset(
        &input,
        0,
        sizeof(input)
    );

    input.protocol_version =
        HARMONIC_PROTOCOL_VERSION;

    input.frame_type =
        HARMONIC_FRAME_TYPE_PATH;

    input.session_id = 301u;
    input.task_id = 401u;

    input.component_id = 2u;








    input.hop_index = 0u;
    input.hop_count = 3u;

    input.useful_len = 4u;

    input.sequence = 5u;
    input.packet_count = 9u;

    input.route_start = 1u;
    input.route_end = 7u;

    for (
        i = 0;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        input.next_hop[i] =
            HARMONIC_UNUSED_NEXT_HOP;
    }

    input.next_hop[0] = 3u;
    input.next_hop[1] = 4u;
    input.next_hop[2] = 7u;

    input.application[0] = 0xa1u;
    input.application[1] = 0xb2u;
    input.application[2] = 0xc3u;
    input.application[3] = 0xd4u;

    input_before = input;

    protocol_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    prep_result =
        harmonic_relay_prepare(
            &input,
            &outgoing,
            raw_out,
            &protocol_status
        );

    if (
        prep_result
        != HARMONIC_RELAY_PREP_OK
        ||
        protocol_status
        != HARMONIC_PROTO_OK
    ) {
        printf(
            "{\"relay_core_selftest\":\"FAIL\","
            "\"reason\":\"prepare\","
            "\"result\":%d,"
            "\"protocol_status\":%d}\n",
            (int)prep_result,
            protocol_status
        );

        return 1;
    }




    if (
        memcmp(
            &input,
            &input_before,
            sizeof(input)
        )
        != 0
    ) {
        printf(
            "{\"relay_core_selftest\":\"FAIL\","
            "\"reason\":\"input_mutated\"}\n"
        );

        return 1;
    }

    if (
        outgoing.hop_index != 1u
        ||
        outgoing.next_hop[
            outgoing.hop_index
        ] != 4u
        ||
        outgoing.session_id
            != input.session_id
        ||
        outgoing.task_id
            != input.task_id
        ||
        outgoing.frame_type
            != input.frame_type
        ||
        outgoing.component_id
            != input.component_id
        ||
        outgoing.sequence
            != input.sequence
        ||
        outgoing.packet_count
            != input.packet_count
        ||
        outgoing.route_start
            != input.route_start
        ||
        outgoing.route_end
            != input.route_end
        ||
        outgoing.useful_len
            != input.useful_len
        ||
        memcmp(
            outgoing.application,
            input.application,
            HARMONIC_APP_BYTES
        )
        != 0
    ) {
        printf(
            "{\"relay_core_selftest\":\"FAIL\","
            "\"reason\":\"hop_or_payload_semantics\"}\n"
        );

        return 1;
    }





    parse_status =
        harmonic_frame_parse(
            raw_out,
            HARMONIC_FRAME_BYTES,
            &parsed_outgoing
        );

    if (
        parse_status
        != HARMONIC_PROTO_OK
        ||
        parsed_outgoing.hop_index
        != 1u
        ||
        parsed_outgoing.next_hop[1]
        != 4u
    ) {
        printf(
            "{\"relay_core_selftest\":\"FAIL\","
            "\"reason\":\"fresh_serialize\","
            "\"parse_status\":%d}\n",
            parse_status
        );

        return 1;
    }




    terminal = input;

    terminal.hop_index =
        (uint8_t)(
            terminal.hop_count - 1u
        );

    protocol_status =
        HARMONIC_PROTO_ERR_ARGUMENT;

    terminal_result =
        harmonic_relay_prepare(
            &terminal,
            &outgoing,
            raw_out,
            &protocol_status
        );

    if (
        terminal_result
        != HARMONIC_RELAY_PREP_TERMINAL
        ||
        protocol_status
        != HARMONIC_PROTO_OK
    ) {
        printf(
            "{\"relay_core_selftest\":\"FAIL\","
            "\"reason\":\"terminal\","
            "\"result\":%d,"
            "\"protocol_status\":%d}\n",
            (int)terminal_result,
            protocol_status
        );

        return 1;
    }





    harmonic_dedup_cache_clear(
        &harmonic_relay_dedup_cache
    );

    dedup_first =
        harmonic_dedup_check_and_mark(
            &harmonic_relay_dedup_cache,
            &input
        );

    dedup_second =
        harmonic_dedup_check_and_mark(
            &harmonic_relay_dedup_cache,
            &input
        );

    dedup_next_hop =
        harmonic_dedup_check_and_mark(
            &harmonic_relay_dedup_cache,
            &parsed_outgoing
        );

    if (
        dedup_first != 0
        ||
        dedup_second != 1
        ||
        dedup_next_hop != 0
    ) {
        printf(
            "{\"relay_core_selftest\":\"FAIL\","
            "\"reason\":\"dedup\","
            "\"first\":%d,"
            "\"second\":%d,"
            "\"next_hop\":%d}\n",
            dedup_first,
            dedup_second,
            dedup_next_hop
        );

        harmonic_dedup_cache_clear(
            &harmonic_relay_dedup_cache
        );

        return 1;
    }

    harmonic_dedup_cache_clear(
        &harmonic_relay_dedup_cache
    );

    printf(
        "{\"relay_core_selftest\":\"PASS\","
        "\"dedup\":\"PASS\","
        "\"dedup_key\":\"session-task-type-component-sequence-hop\","
        "\"input_immutable\":\"PASS\","
        "\"hop_advance\":\"PASS\","
        "\"next_receiver\":4,"
        "\"terminal_detection\":\"PASS\","
        "\"fresh_serialize_crc\":\"PASS\","
        "\"radio_tx\":false}\n"
    );

    return 0;
}


































static int harmonic_build_onehop0(
    harmonic_frame_t *frame,
    uint16_t session_id)
{
    unsigned int i;

    if (frame == NULL) {
        return HARMONIC_PROTO_ERR_ARGUMENT;
    }

    memset(
        frame,
        0,
        sizeof(*frame)
    );

    frame->protocol_version =
        HARMONIC_PROTOCOL_VERSION;

    frame->frame_type =
        HARMONIC_FRAME_TYPE_PATH;

    frame->session_id =
        session_id;

    frame->task_id =
        0u;

    frame->component_id =
        0u;

    frame->hop_index =
        0u;

    frame->hop_count =
        1u;

    frame->useful_len =
        88u;

    frame->sequence =
        0u;

    frame->packet_count =
        51u;

    frame->route_start =
        1u;

    frame->route_end =
        8u;

    for (
        i = 0u;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        frame->next_hop[i] =
            HARMONIC_UNUSED_NEXT_HOP;
    }

    frame->next_hop[0] =
        8u;

    for (
        i = 0u;
        i < HARMONIC_APP_BYTES;
        i++
    ) {
        frame->application[i] =
            (uint8_t)i;
    }

    return
        harmonic_frame_semantic_validate(
            frame
        );
}







static int harmonic_inject_onehop0_test_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t tx;
    harmonic_frame_t rx;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int i;

    int status;

    (void)argv;

    if (argc != 1) {
        printf(
            "Usage: inject_onehop0_test\n"
        );

        return 1;
    }

    status =
        harmonic_build_onehop0(
            &tx,
            1u
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"source_inject_selftest\":\"FAIL\","
            "\"stage\":\"build\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    status =
        harmonic_frame_serialize(
            &tx,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"source_inject_selftest\":\"FAIL\","
            "\"stage\":\"serialize\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    status =
        harmonic_frame_parse(
            raw,
            HARMONIC_FRAME_BYTES,
            &rx
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"source_inject_selftest\":\"FAIL\","
            "\"stage\":\"parse\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    if (
        rx.protocol_version
            != HARMONIC_PROTOCOL_VERSION
        ||
        rx.frame_type
            != HARMONIC_FRAME_TYPE_PATH
        ||
        rx.session_id != 1u
        ||
        rx.task_id != 0u
        ||
        rx.component_id != 0u
        ||
        rx.hop_index != 0u
        ||
        rx.hop_count != 1u
        ||
        rx.useful_len != 88u
        ||
        rx.sequence != 0u
        ||
        rx.packet_count != 51u
        ||
        rx.route_start != 1u
        ||
        rx.route_end != 8u
        ||
        rx.next_hop[0] != 8u
    ) {
        printf(
            "{\"source_inject_selftest\":\"FAIL\","
            "\"stage\":\"fields\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    for (
        i = 1u;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        if (
            rx.next_hop[i]
            != HARMONIC_UNUSED_NEXT_HOP
        ) {
            printf(
                "{\"source_inject_selftest\":\"FAIL\","
                "\"stage\":\"unused_hops\","
                "\"index\":%u,"
                "\"radio_tx\":false}\n",
                i
            );

            return 1;
        }
    }

    for (
        i = 0u;
        i < HARMONIC_APP_BYTES;
        i++
    ) {
        if (
            rx.application[i]
            != (uint8_t)i
        ) {
            printf(
                "{\"source_inject_selftest\":\"FAIL\","
                "\"stage\":\"application\","
                "\"index\":%u,"
                "\"radio_tx\":false}\n",
                i
            );

            return 1;
        }
    }

    printf(
        "{\"source_inject_selftest\":\"PASS\","
        "\"global_packet_row\":0,"
        "\"task\":0,"
        "\"component\":0,"
        "\"sequence\":0,"
        "\"packet_count\":51,"
        "\"useful_len\":88,"
        "\"route\":\"1->8\","
        "\"hop_index\":0,"
        "\"hop_count\":1,"
        "\"payload_pattern\":\"byte_index_0_to_87\","
        "\"frame_bytes\":%u,"
        "\"radio_tx\":false}\n",
        (unsigned int)HARMONIC_FRAME_BYTES
    );

    return 0;
}






















static int harmonic_inject_onehop0_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t frame;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int session_value;

    uint16_t wire_crc;
    uint16_t app_crc;

    uint32_t submit_t_us;
    uint32_t submit_done_t_us;

    int status;
    int tx_status;

    if (argc != 2) {
        printf(
            "Usage: inject_onehop0 "
            "<session_id:1..65535>\n"
        );

        return 1;
    }

    if (
        sscanf(
            argv[1],
            "%u",
            &session_value
        )
        != 1
        ||
        session_value < 1u
        ||
        session_value > 65535u
    ) {
        printf(
            "{\"harmonic_source\":\"reject\","
            "\"reason\":\"session_id\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    if (
        !harmonic_local_node_configured
    ) {
        printf(
            "{\"harmonic_source\":\"reject\","
            "\"reason\":\"node_unconfigured\","
            "\"required_node\":1,"
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    if (
        harmonic_local_node_id != 1u
    ) {
        printf(
            "{\"harmonic_source\":\"reject\","
            "\"reason\":\"wrong_source_node\","
            "\"local\":%u,"
            "\"required_node\":1,"
            "\"radio_tx\":false}\n",
            (unsigned int)
                harmonic_local_node_id
        );

        return 1;
    }






    if (
        conf.channel != 26u
        ||
        conf.power != -17
    ) {
        printf(
            "{\"harmonic_source\":\"reject\","
            "\"reason\":\"radio_config\","
            "\"channel\":%u,"
            "\"power\":%d,"
            "\"required_channel\":26,"
            "\"required_power\":-17,"
            "\"radio_tx\":false}\n",
            (unsigned int)conf.channel,
            (int)conf.power
        );

        return 1;
    }

    status =
        harmonic_build_onehop0(
            &frame,
            (uint16_t)session_value
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"harmonic_source\":\"reject\","
            "\"reason\":\"build\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }




    if (
        frame.route_start
            != harmonic_local_node_id
        ||
        frame.next_hop[0] != 8u
        ||
        frame.route_end != 8u
        ||
        frame.hop_count != 1u
        ||
        frame.hop_index != 0u
    ) {
        printf(
            "{\"harmonic_source\":\"reject\","
            "\"reason\":\"route_consistency\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    status =
        harmonic_frame_serialize(
            &frame,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"harmonic_source\":\"reject\","
            "\"reason\":\"serialize\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    wire_crc =
        harmonic_get_u16_le(
            &raw[HOFF_CRC]
        );

    app_crc =
        crc16_ccitt_calc(
            frame.application,
            frame.useful_len
        );

    submit_t_us =
        xtimer_now_usec();

    conf.radio_mode =
        MODE_TX;

    tx_status =
        harmonic_broadcast_send_raw(
            raw
        );

    conf.radio_mode =
        MODE_RX;

    submit_done_t_us =
        xtimer_now_usec();

    if (tx_status != 0) {
        printf(
            "{\"harmonic_source\":\"inject\","
            "\"ok\":false,"
            "\"broadcast\":true,"
            "\"retry\":false,"
            "\"frames_emitted\":1,"
            "\"session\":%u,"
            "\"task\":0,"
            "\"type\":1,"
            "\"component\":0,"
            "\"sequence\":0,"
            "\"packet_count\":51,"
            "\"hop_index\":0,"
            "\"hop_count\":1,"
            "\"route_start\":1,"
            "\"route_end\":8,"
            "\"next_receiver\":8,"
            "\"useful_len\":88,"
            "\"app_crc16\":%u,"
            "\"wire_crc16\":%u,"
            "\"submit_t_us\":%lu,"
            "\"submit_done_t_us\":%lu}\n",
            session_value,
            (unsigned int)app_crc,
            (unsigned int)wire_crc,
            (unsigned long)submit_t_us,
            (unsigned long)submit_done_t_us
        );

        return 1;
    }

    printf(
        "{\"harmonic_source\":\"inject\","
        "\"ok\":true,"
        "\"broadcast\":true,"
        "\"retry\":false,"
        "\"frames_emitted\":1,"
        "\"session\":%u,"
        "\"task\":0,"
        "\"type\":1,"
        "\"component\":0,"
        "\"sequence\":0,"
        "\"packet_count\":51,"
        "\"hop_index\":0,"
        "\"hop_count\":1,"
        "\"route_start\":1,"
        "\"route_end\":8,"
        "\"next_receiver\":8,"
        "\"useful_len\":88,"
        "\"payload_pattern\":\"byte_index_0_to_87\","
        "\"app_crc16\":%u,"
        "\"wire_crc16\":%u,"
        "\"submit_t_us\":%lu,"
        "\"submit_done_t_us\":%lu}\n",
        session_value,
        (unsigned int)app_crc,
        (unsigned int)wire_crc,
        (unsigned long)submit_t_us,
        (unsigned long)submit_done_t_us
    );

    return 0;
}


































static int harmonic_build_fallback_17_11(
    harmonic_frame_t *frame,
    uint16_t session_id)
{
    unsigned int i;

    if (frame == NULL) {
        return HARMONIC_PROTO_ERR_ARGUMENT;
    }

    memset(
        frame,
        0,
        sizeof(*frame)
    );

    frame->protocol_version =
        HARMONIC_PROTOCOL_VERSION;

    frame->frame_type =
        HARMONIC_FRAME_TYPE_PATH;

    frame->session_id =
        session_id;

    frame->task_id =
        1u;

    frame->component_id =
        0u;

    frame->hop_index =
        0u;

    frame->hop_count =
        1u;

    frame->useful_len =
        88u;

    frame->sequence =
        0u;

    frame->packet_count =
        39u;

    frame->route_start =
        17u;

    frame->route_end =
        11u;

    for (
        i = 0u;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        frame->next_hop[i] =
            HARMONIC_UNUSED_NEXT_HOP;
    }

    frame->next_hop[0] =
        11u;

    for (
        i = 0u;
        i < HARMONIC_APP_BYTES;
        i++
    ) {
        frame->application[i] =
            (uint8_t)i;
    }

    return
        harmonic_frame_semantic_validate(
            frame
        );
}





static int harmonic_fallback_17_11_test_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t tx;
    harmonic_frame_t rx;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int i;

    int status;

    (void)argv;

    if (argc != 1) {
        printf(
            "Usage: inject_fallback_17_11_test\n"
        );

        return 1;
    }

    status =
        harmonic_build_fallback_17_11(
            &tx,
            1u
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"fallback_source_selftest\":\"FAIL\","
            "\"stage\":\"build\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    status =
        harmonic_frame_serialize(
            &tx,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"fallback_source_selftest\":\"FAIL\","
            "\"stage\":\"serialize\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    status =
        harmonic_frame_parse(
            raw,
            HARMONIC_FRAME_BYTES,
            &rx
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"fallback_source_selftest\":\"FAIL\","
            "\"stage\":\"parse\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    if (
        rx.protocol_version
            != HARMONIC_PROTOCOL_VERSION
        ||
        rx.frame_type
            != HARMONIC_FRAME_TYPE_PATH
        ||
        rx.session_id != 1u
        ||
        rx.task_id != 1u
        ||
        rx.component_id != 0u
        ||
        rx.hop_index != 0u
        ||
        rx.hop_count != 1u
        ||
        rx.useful_len != 88u
        ||
        rx.sequence != 0u
        ||
        rx.packet_count != 39u
        ||
        rx.route_start != 17u
        ||
        rx.route_end != 11u
        ||
        rx.next_hop[0] != 11u
    ) {
        printf(
            "{\"fallback_source_selftest\":\"FAIL\","
            "\"stage\":\"fields\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    for (
        i = 1u;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        if (
            rx.next_hop[i]
            != HARMONIC_UNUSED_NEXT_HOP
        ) {
            printf(
                "{\"fallback_source_selftest\":\"FAIL\","
                "\"stage\":\"unused_hops\","
                "\"index\":%u,"
                "\"radio_tx\":false}\n",
                i
            );

            return 1;
        }
    }

    for (
        i = 0u;
        i < HARMONIC_APP_BYTES;
        i++
    ) {
        if (
            rx.application[i]
            != (uint8_t)i
        ) {
            printf(
                "{\"fallback_source_selftest\":\"FAIL\","
                "\"stage\":\"application\","
                "\"index\":%u,"
                "\"radio_tx\":false}\n",
                i
            );

            return 1;
        }
    }

    printf(
        "{\"fallback_source_selftest\":\"PASS\","
        "\"global_packet_row\":88,"
        "\"global_component_row\":5,"
        "\"task\":1,"
        "\"component\":0,"
        "\"sequence\":0,"
        "\"packet_count\":39,"
        "\"useful_len\":88,"
        "\"route\":\"17->11\","
        "\"hop_index\":0,"
        "\"hop_count\":1,"
        "\"payload_pattern\":\"byte_index_0_to_87\","
        "\"frame_bytes\":%u,"
        "\"radio_tx\":false}\n",
        (unsigned int)HARMONIC_FRAME_BYTES
    );

    return 0;
}

















static int harmonic_fallback_17_11_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t frame;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int session_value;

    uint16_t wire_crc;
    uint16_t app_crc;

    uint32_t submit_t_us;
    uint32_t submit_done_t_us;

    int status;
    int tx_status;

    if (argc != 2) {
        printf(
            "Usage: inject_fallback_17_11 "
            "<session_id:1..65535>\n"
        );

        return 1;
    }

    if (
        sscanf(
            argv[1],
            "%u",
            &session_value
        )
        != 1
        ||
        session_value < 1u
        ||
        session_value > 65535u
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"session_id\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    if (
        !harmonic_local_node_configured
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"node_unconfigured\","
            "\"required_node\":17,"
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    if (
        harmonic_local_node_id != 17u
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"wrong_source_node\","
            "\"local\":%u,"
            "\"required_node\":17,"
            "\"radio_tx\":false}\n",
            (unsigned int)
                harmonic_local_node_id
        );

        return 1;
    }

    if (
        conf.channel != 26u
        ||
        conf.power != -17
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"radio_config\","
            "\"channel\":%u,"
            "\"power\":%d,"
            "\"required_channel\":26,"
            "\"required_power\":-17,"
            "\"radio_tx\":false}\n",
            (unsigned int)conf.channel,
            (int)conf.power
        );

        return 1;
    }

    status =
        harmonic_build_fallback_17_11(
            &frame,
            (uint16_t)session_value
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"build\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    if (
        frame.route_start
            != harmonic_local_node_id
        ||
        frame.next_hop[0] != 11u
        ||
        frame.route_end != 11u
        ||
        frame.hop_count != 1u
        ||
        frame.hop_index != 0u
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"route_consistency\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    status =
        harmonic_frame_serialize(
            &frame,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"serialize\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    wire_crc =
        harmonic_get_u16_le(
            &raw[HOFF_CRC]
        );

    app_crc =
        crc16_ccitt_calc(
            frame.application,
            frame.useful_len
        );

    submit_t_us =
        xtimer_now_usec();

    conf.radio_mode =
        MODE_TX;

    tx_status =
        harmonic_broadcast_send_raw(
            raw
        );

    conf.radio_mode =
        MODE_RX;

    submit_done_t_us =
        xtimer_now_usec();

    if (tx_status != 0) {
        printf(
            "{\"harmonic_fallback_source\":\"inject\","
            "\"ok\":false,"
            "\"global_packet_row\":88,"
            "\"broadcast\":true,"
            "\"retry\":false,"
            "\"frames_emitted\":1,"
            "\"session\":%u,"
            "\"task\":1,"
            "\"type\":1,"
            "\"component\":0,"
            "\"sequence\":0,"
            "\"packet_count\":39,"
            "\"hop_index\":0,"
            "\"hop_count\":1,"
            "\"route_start\":17,"
            "\"route_end\":11,"
            "\"next_receiver\":11,"
            "\"useful_len\":88,"
            "\"app_crc16\":%u,"
            "\"wire_crc16\":%u,"
            "\"submit_t_us\":%lu,"
            "\"submit_done_t_us\":%lu}\n",
            session_value,
            (unsigned int)app_crc,
            (unsigned int)wire_crc,
            (unsigned long)submit_t_us,
            (unsigned long)submit_done_t_us
        );

        return 1;
    }

    printf(
        "{\"harmonic_fallback_source\":\"inject\","
        "\"ok\":true,"
        "\"global_packet_row\":88,"
        "\"broadcast\":true,"
        "\"retry\":false,"
        "\"frames_emitted\":1,"
        "\"session\":%u,"
        "\"task\":1,"
        "\"type\":1,"
        "\"component\":0,"
        "\"sequence\":0,"
        "\"packet_count\":39,"
        "\"hop_index\":0,"
        "\"hop_count\":1,"
        "\"route_start\":17,"
        "\"route_end\":11,"
        "\"next_receiver\":11,"
        "\"useful_len\":88,"
        "\"payload_pattern\":\"byte_index_0_to_87\","
        "\"app_crc16\":%u,"
        "\"wire_crc16\":%u,"
        "\"submit_t_us\":%lu,"
        "\"submit_done_t_us\":%lu}\n",
        session_value,
        (unsigned int)app_crc,
        (unsigned int)wire_crc,
        (unsigned long)submit_t_us,
        (unsigned long)submit_done_t_us
    );

    return 0;
}

















































static int harmonic_build_fallback_17_8(
    harmonic_frame_t *frame,
    uint16_t session_id)
{
    unsigned int i;

    if (frame == NULL) {
        return HARMONIC_PROTO_ERR_ARGUMENT;
    }

    memset(
        frame,
        0,
        sizeof(*frame)
    );

    frame->protocol_version =
        HARMONIC_PROTOCOL_VERSION;

    frame->frame_type =
        HARMONIC_FRAME_TYPE_PATH;

    frame->session_id =
        session_id;

    frame->task_id =
        5u;

    frame->component_id =
        0u;

    frame->hop_index =
        0u;

    frame->hop_count =
        1u;

    frame->useful_len =
        88u;

    frame->sequence =
        0u;

    frame->packet_count =
        66u;

    frame->route_start =
        17u;

    frame->route_end =
        8u;

    for (
        i = 0u;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        frame->next_hop[i] =
            HARMONIC_UNUSED_NEXT_HOP;
    }

    frame->next_hop[0] =
        8u;

    for (
        i = 0u;
        i < HARMONIC_APP_BYTES;
        i++
    ) {
        frame->application[i] =
            (uint8_t)i;
    }

    return
        harmonic_frame_semantic_validate(
            frame
        );
}





static int harmonic_fallback_17_8_test_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t tx;
    harmonic_frame_t rx;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int i;

    int status;

    (void)argv;

    if (argc != 1) {
        printf(
            "Usage: inject_fallback_17_8_test\n"
        );

        return 1;
    }

    status =
        harmonic_build_fallback_17_8(
            &tx,
            1u
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"fallback_source_selftest\":\"FAIL\","
            "\"stage\":\"build\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    status =
        harmonic_frame_serialize(
            &tx,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"fallback_source_selftest\":\"FAIL\","
            "\"stage\":\"serialize\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    status =
        harmonic_frame_parse(
            raw,
            HARMONIC_FRAME_BYTES,
            &rx
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"fallback_source_selftest\":\"FAIL\","
            "\"stage\":\"parse\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    if (
        rx.protocol_version
            != HARMONIC_PROTOCOL_VERSION
        ||
        rx.frame_type
            != HARMONIC_FRAME_TYPE_PATH
        ||
        rx.session_id != 1u
        ||
        rx.task_id != 5u
        ||
        rx.component_id != 0u
        ||
        rx.hop_index != 0u
        ||
        rx.hop_count != 1u
        ||
        rx.useful_len != 88u
        ||
        rx.sequence != 0u
        ||
        rx.packet_count != 66u
        ||
        rx.route_start != 17u
        ||
        rx.route_end != 8u
        ||
        rx.next_hop[0] != 8u
    ) {
        printf(
            "{\"fallback_source_selftest\":\"FAIL\","
            "\"stage\":\"fields\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    for (
        i = 1u;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        if (
            rx.next_hop[i]
            != HARMONIC_UNUSED_NEXT_HOP
        ) {
            printf(
                "{\"fallback_source_selftest\":\"FAIL\","
                "\"stage\":\"unused_hops\","
                "\"index\":%u,"
                "\"radio_tx\":false}\n",
                i
            );

            return 1;
        }
    }

    for (
        i = 0u;
        i < HARMONIC_APP_BYTES;
        i++
    ) {
        if (
            rx.application[i]
            != (uint8_t)i
        ) {
            printf(
                "{\"fallback_source_selftest\":\"FAIL\","
                "\"stage\":\"application\","
                "\"index\":%u,"
                "\"radio_tx\":false}\n",
                i
            );

            return 1;
        }
    }

    printf(
        "{\"fallback_source_selftest\":\"PASS\","
        "\"global_packet_row\":443,"
        "\"global_component_row\":29,"
        "\"task\":5,"
        "\"component\":0,"
        "\"sequence\":0,"
        "\"packet_count\":66,"
        "\"useful_len\":88,"
        "\"route\":\"17->8\","
        "\"hop_index\":0,"
        "\"hop_count\":1,"
        "\"payload_pattern\":\"byte_index_0_to_87\","
        "\"frame_bytes\":%u,"
        "\"radio_tx\":false}\n",
        (unsigned int)HARMONIC_FRAME_BYTES
    );

    return 0;
}

















static int harmonic_fallback_17_8_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t frame;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int session_value;

    uint16_t wire_crc;
    uint16_t app_crc;

    uint32_t submit_t_us;
    uint32_t submit_done_t_us;

    int status;
    int tx_status;

    if (argc != 2) {
        printf(
            "Usage: inject_fallback_17_8 "
            "<session_id:1..65535>\n"
        );

        return 1;
    }

    if (
        sscanf(
            argv[1],
            "%u",
            &session_value
        )
        != 1
        ||
        session_value < 1u
        ||
        session_value > 65535u
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"session_id\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    if (
        !harmonic_local_node_configured
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"node_unconfigured\","
            "\"required_node\":17,"
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    if (
        harmonic_local_node_id != 17u
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"wrong_source_node\","
            "\"local\":%u,"
            "\"required_node\":17,"
            "\"radio_tx\":false}\n",
            (unsigned int)
                harmonic_local_node_id
        );

        return 1;
    }

    if (
        conf.channel != 26u
        ||
        conf.power != -17
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"radio_config\","
            "\"channel\":%u,"
            "\"power\":%d,"
            "\"required_channel\":26,"
            "\"required_power\":-17,"
            "\"radio_tx\":false}\n",
            (unsigned int)conf.channel,
            (int)conf.power
        );

        return 1;
    }

    status =
        harmonic_build_fallback_17_8(
            &frame,
            (uint16_t)session_value
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"build\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    if (
        frame.route_start
            != harmonic_local_node_id
        ||
        frame.next_hop[0] != 8u
        ||
        frame.route_end != 8u
        ||
        frame.hop_count != 1u
        ||
        frame.hop_index != 0u
    ) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"route_consistency\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    status =
        harmonic_frame_serialize(
            &frame,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"harmonic_fallback_source\":\"reject\","
            "\"reason\":\"serialize\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    wire_crc =
        harmonic_get_u16_le(
            &raw[HOFF_CRC]
        );

    app_crc =
        crc16_ccitt_calc(
            frame.application,
            frame.useful_len
        );

    submit_t_us =
        xtimer_now_usec();

    conf.radio_mode =
        MODE_TX;

    tx_status =
        harmonic_broadcast_send_raw(
            raw
        );

    conf.radio_mode =
        MODE_RX;

    submit_done_t_us =
        xtimer_now_usec();

    if (tx_status != 0) {
        printf(
            "{\"harmonic_fallback_source\":\"inject\","
            "\"ok\":false,"
            "\"global_packet_row\":443,"
            "\"broadcast\":true,"
            "\"retry\":false,"
            "\"frames_emitted\":1,"
            "\"session\":%u,"
            "\"task\":5,"
            "\"type\":1,"
            "\"component\":0,"
            "\"sequence\":0,"
            "\"packet_count\":66,"
            "\"hop_index\":0,"
            "\"hop_count\":1,"
            "\"route_start\":17,"
            "\"route_end\":8,"
            "\"next_receiver\":8,"
            "\"useful_len\":88,"
            "\"app_crc16\":%u,"
            "\"wire_crc16\":%u,"
            "\"submit_t_us\":%lu,"
            "\"submit_done_t_us\":%lu}\n",
            session_value,
            (unsigned int)app_crc,
            (unsigned int)wire_crc,
            (unsigned long)submit_t_us,
            (unsigned long)submit_done_t_us
        );

        return 1;
    }

    printf(
        "{\"harmonic_fallback_source\":\"inject\","
        "\"ok\":true,"
        "\"global_packet_row\":443,"
        "\"broadcast\":true,"
        "\"retry\":false,"
        "\"frames_emitted\":1,"
        "\"session\":%u,"
        "\"task\":5,"
        "\"type\":1,"
        "\"component\":0,"
        "\"sequence\":0,"
        "\"packet_count\":66,"
        "\"hop_index\":0,"
        "\"hop_count\":1,"
        "\"route_start\":17,"
        "\"route_end\":8,"
        "\"next_receiver\":8,"
        "\"useful_len\":88,"
        "\"payload_pattern\":\"byte_index_0_to_87\","
        "\"app_crc16\":%u,"
        "\"wire_crc16\":%u,"
        "\"submit_t_us\":%lu,"
        "\"submit_done_t_us\":%lu}\n",
        session_value,
        (unsigned int)app_crc,
        (unsigned int)wire_crc,
        (unsigned long)submit_t_us,
        (unsigned long)submit_done_t_us
    );

    return 0;
}





































static int harmonic_build_multihop_17_4_8(
    harmonic_frame_t *frame,
    uint16_t session_id)
{
    unsigned int i;

    if (frame == NULL) {
        return HARMONIC_PROTO_ERR_ARGUMENT;
    }

    memset(
        frame,
        0,
        sizeof(*frame)
    );

    frame->protocol_version =
        HARMONIC_PROTOCOL_VERSION;

    frame->frame_type =
        HARMONIC_FRAME_TYPE_PATH;

    frame->session_id =
        session_id;

    frame->task_id =
        5u;

    frame->component_id =
        1u;

    frame->hop_index =
        0u;

    frame->hop_count =
        2u;

    frame->useful_len =
        88u;

    frame->sequence =
        0u;

    frame->packet_count =
        9u;

    frame->route_start =
        17u;

    frame->route_end =
        8u;

    for (
        i = 0u;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        frame->next_hop[i] =
            HARMONIC_UNUSED_NEXT_HOP;
    }

    frame->next_hop[0] =
        4u;

    frame->next_hop[1] =
        8u;

    for (
        i = 0u;
        i < HARMONIC_APP_BYTES;
        i++
    ) {
        frame->application[i] =
            (uint8_t)i;
    }

    return
        harmonic_frame_semantic_validate(
            frame
        );
}





static int harmonic_multihop_17_4_8_test_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t tx;
    harmonic_frame_t rx;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int i;

    int status;

    (void)argv;

    if (argc != 1) {
        printf(
            "Usage: inject_multihop_17_4_8_test\n"
        );

        return 1;
    }

    status =
        harmonic_build_multihop_17_4_8(
            &tx,
            1u
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"multihop_source_selftest\":\"FAIL\","
            "\"stage\":\"build\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    status =
        harmonic_frame_serialize(
            &tx,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"multihop_source_selftest\":\"FAIL\","
            "\"stage\":\"serialize\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    status =
        harmonic_frame_parse(
            raw,
            HARMONIC_FRAME_BYTES,
            &rx
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"multihop_source_selftest\":\"FAIL\","
            "\"stage\":\"parse\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    if (
        rx.protocol_version
            != HARMONIC_PROTOCOL_VERSION
        ||
        rx.frame_type
            != HARMONIC_FRAME_TYPE_PATH
        ||
        rx.session_id != 1u
        ||
        rx.task_id != 5u
        ||
        rx.component_id != 1u
        ||
        rx.hop_index != 0u
        ||
        rx.hop_count != 2u
        ||
        rx.useful_len != 88u
        ||
        rx.sequence != 0u
        ||
        rx.packet_count != 9u
        ||
        rx.route_start != 17u
        ||
        rx.route_end != 8u
        ||
        rx.next_hop[0] != 4u
        ||
        rx.next_hop[1] != 8u
    ) {
        printf(
            "{\"multihop_source_selftest\":\"FAIL\","
            "\"stage\":\"fields\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    for (
        i = 2u;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        if (
            rx.next_hop[i]
            != HARMONIC_UNUSED_NEXT_HOP
        ) {
            printf(
                "{\"multihop_source_selftest\":\"FAIL\","
                "\"stage\":\"unused_route\","
                "\"index\":%u,"
                "\"radio_tx\":false}\n",
                i
            );

            return 1;
        }
    }

    for (
        i = 0u;
        i < HARMONIC_APP_BYTES;
        i++
    ) {
        if (
            rx.application[i]
            != (uint8_t)i
        ) {
            printf(
                "{\"multihop_source_selftest\":\"FAIL\","
                "\"stage\":\"application\","
                "\"index\":%u,"
                "\"radio_tx\":false}\n",
                i
            );

            return 1;
        }
    }

    printf(
        "{\"multihop_source_selftest\":\"PASS\","
        "\"global_packet_row\":509,"
        "\"global_component_row\":30,"
        "\"task\":5,"
        "\"component\":1,"
        "\"sequence\":0,"
        "\"packet_count\":9,"
        "\"useful_len\":88,"
        "\"route\":\"17->4->8\","
        "\"hop_index\":0,"
        "\"hop_count\":2,"
        "\"next_hop_0\":4,"
        "\"next_hop_1\":8,"
        "\"payload_pattern\":\"byte_index_0_to_87\","
        "\"frame_bytes\":%u,"
        "\"radio_tx\":false}\n",
        (unsigned int)HARMONIC_FRAME_BYTES
    );

    return 0;
}





















static int harmonic_multihop_17_4_8_cmd(
    int argc,
    char **argv)
{
    harmonic_frame_t frame;

    uint8_t raw[
        HARMONIC_FRAME_BYTES
    ];

    unsigned int session_value;

    uint16_t wire_crc;
    uint16_t app_crc;

    uint32_t submit_t_us;
    uint32_t submit_done_t_us;

    int status;
    int tx_status;

    if (argc != 2) {
        printf(
            "Usage: inject_multihop_17_4_8 "
            "<session_id:1..65535>\n"
        );

        return 1;
    }

    if (
        sscanf(
            argv[1],
            "%u",
            &session_value
        )
        != 1
        ||
        session_value < 1u
        ||
        session_value > 65535u
    ) {
        printf(
            "{\"harmonic_multihop_source\":\"reject\","
            "\"reason\":\"session_id\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    if (
        !harmonic_local_node_configured
    ) {
        printf(
            "{\"harmonic_multihop_source\":\"reject\","
            "\"reason\":\"node_unconfigured\","
            "\"required_node\":17,"
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    if (
        harmonic_local_node_id != 17u
    ) {
        printf(
            "{\"harmonic_multihop_source\":\"reject\","
            "\"reason\":\"wrong_source_node\","
            "\"local\":%u,"
            "\"required_node\":17,"
            "\"radio_tx\":false}\n",
            (unsigned int)
                harmonic_local_node_id
        );

        return 1;
    }

    if (
        conf.channel != 26u
        ||
        conf.power != -17
    ) {
        printf(
            "{\"harmonic_multihop_source\":\"reject\","
            "\"reason\":\"radio_config\","
            "\"channel\":%u,"
            "\"power\":%d,"
            "\"required_channel\":26,"
            "\"required_power\":-17,"
            "\"radio_tx\":false}\n",
            (unsigned int)conf.channel,
            (int)conf.power
        );

        return 1;
    }

    status =
        harmonic_build_multihop_17_4_8(
            &frame,
            (uint16_t)session_value
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"harmonic_multihop_source\":\"reject\","
            "\"reason\":\"build\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    if (
        frame.route_start
            != harmonic_local_node_id
        ||
        frame.next_hop[0] != 4u
        ||
        frame.next_hop[1] != 8u
        ||
        frame.route_end != 8u
        ||
        frame.hop_count != 2u
        ||
        frame.hop_index != 0u
    ) {
        printf(
            "{\"harmonic_multihop_source\":\"reject\","
            "\"reason\":\"route_consistency\","
            "\"radio_tx\":false}\n"
        );

        return 1;
    }

    status =
        harmonic_frame_serialize(
            &frame,
            raw
        );

    if (status != HARMONIC_PROTO_OK) {
        printf(
            "{\"harmonic_multihop_source\":\"reject\","
            "\"reason\":\"serialize\","
            "\"status\":%d,"
            "\"radio_tx\":false}\n",
            status
        );

        return 1;
    }

    wire_crc =
        harmonic_get_u16_le(
            &raw[HOFF_CRC]
        );

    app_crc =
        crc16_ccitt_calc(
            frame.application,
            frame.useful_len
        );

    submit_t_us =
        xtimer_now_usec();

    conf.radio_mode =
        MODE_TX;

    tx_status =
        harmonic_broadcast_send_raw(
            raw
        );

    conf.radio_mode =
        MODE_RX;

    submit_done_t_us =
        xtimer_now_usec();

    if (tx_status != 0) {
        printf(
            "{\"harmonic_multihop_source\":\"inject\","
            "\"ok\":false,"
            "\"global_packet_row\":509,"
            "\"broadcast\":true,"
            "\"retry\":false,"
            "\"frames_emitted\":1,"
            "\"session\":%u,"
            "\"task\":5,"
            "\"type\":1,"
            "\"component\":1,"
            "\"sequence\":0,"
            "\"packet_count\":9,"
            "\"hop_index\":0,"
            "\"hop_count\":2,"
            "\"route_start\":17,"
            "\"route_end\":8,"
            "\"next_receiver\":4,"
            "\"useful_len\":88,"
            "\"app_crc16\":%u,"
            "\"wire_crc16\":%u,"
            "\"submit_t_us\":%lu,"
            "\"submit_done_t_us\":%lu}\n",
            session_value,
            (unsigned int)app_crc,
            (unsigned int)wire_crc,
            (unsigned long)submit_t_us,
            (unsigned long)submit_done_t_us
        );

        return 1;
    }

    printf(
        "{\"harmonic_multihop_source\":\"inject\","
        "\"ok\":true,"
        "\"global_packet_row\":509,"
        "\"broadcast\":true,"
        "\"retry\":false,"
        "\"frames_emitted\":1,"
        "\"session\":%u,"
        "\"task\":5,"
        "\"type\":1,"
        "\"component\":1,"
        "\"sequence\":0,"
        "\"packet_count\":9,"
        "\"hop_index\":0,"
        "\"hop_count\":2,"
        "\"route_start\":17,"
        "\"route_end\":8,"
        "\"next_receiver\":4,"
        "\"useful_len\":88,"
        "\"payload_pattern\":\"byte_index_0_to_87\","
        "\"app_crc16\":%u,"
        "\"wire_crc16\":%u,"
        "\"submit_t_us\":%lu,"
        "\"submit_done_t_us\":%lu}\n",
        session_value,
        (unsigned int)app_crc,
        (unsigned int)wire_crc,
        (unsigned long)submit_t_us,
        (unsigned long)submit_done_t_us
    );

    return 0;
}

static const shell_command_t shell_commands[] = {
    { "node", "set/show local M3 node id", harmonic_node_cmd},
    { "proto_test", "test HARMONIC wire protocol", harmonic_proto_test_cmd},
    { "rx_gate_test", "test HARMONIC RX gate", harmonic_rx_gate_test_cmd},
    { "relay_core_test", "test relay prep/dedup without TX", harmonic_relay_core_test_cmd},
    { "inject_onehop0_test", "test frozen one-hop source vector without TX", harmonic_inject_onehop0_test_cmd},
    { "inject_onehop0", "emit one frozen HARMONIC one-hop frame", harmonic_inject_onehop0_cmd},
    { "inject_fallback_17_11_test", "test frozen fallback 17->11 without TX", harmonic_fallback_17_11_test_cmd},
    { "inject_fallback_17_11", "emit one frozen fallback 17->11 frame", harmonic_fallback_17_11_cmd},
    { "inject_fallback_17_8_test", "test frozen fallback 17->8 without TX", harmonic_fallback_17_8_test_cmd},
    { "inject_fallback_17_8", "emit one frozen fallback 17->8 frame", harmonic_fallback_17_8_cmd},
    { "inject_multihop_17_4_8_test", "test frozen multi-hop 17->4->8 without TX", harmonic_multihop_17_4_8_test_cmd},
    { "inject_multihop_17_4_8", "emit one frozen multi-hop 17->4->8 frame", harmonic_multihop_17_4_8_cmd},
    { "send", "send packets", send_pkt_cmd},
    { "show", "show recv", show_cmd},
    { "clear", "clear recv", clear_cmd},
    { "channel", "change channel", set_channel_cmd},
    { "power", "change power", set_power_cmd},
    { NULL, NULL, NULL }
};

static void _recv_handle_pkt(gnrc_pktsnip_t *pkt)
{




    gnrc_pktsnip_t *snip = pkt;
    gnrc_pktsnip_t *payload = NULL;
    gnrc_netif_hdr_t *hdr = NULL;

    while (snip != NULL) {
        switch (snip->type) {
            case GNRC_NETTYPE_UNDEF:
                payload = snip;
            break;

            case GNRC_NETTYPE_NETIF:
                hdr = snip->data;
            break;

            default:
            break;
        }

        snip = snip->next;
    }

    if (payload != NULL && hdr != NULL) {
        harmonic_rx_result_t harmonic_result;

        DEBUG("Received packet:\n");
        HEX_DUMP(
            payload->data,
            payload->size,
            OD_WIDTH_DEFAULT
        );






        harmonic_result =
            harmonic_rx_handle(
                payload->data,
                payload->size,
                hdr->rssi,
                hdr->lqi
            );

        if (
            harmonic_result
            == HARMONIC_RX_NOT_HARMONIC
        ) {
            recv_logger_add(
                &recv_logger,
                payload->data,
                payload->size,
                hdr->rssi,
                hdr->lqi
            );
        }
    }
    else {
        DEBUG(
            "RX packet missing payload or NETIF metadata\n"
        );
    }

    gnrc_pktbuf_release(pkt);
}





void *recv_thread(void *arg)
{
    (void) arg;
    msg_t recv_thread_msg_queue[RECV_QUEUE_SIZE];
    msg_init_queue(recv_thread_msg_queue, RECV_QUEUE_SIZE);
    gnrc_pktsnip_t *pkt = NULL;
    gnrc_netreg_entry_t me_reg = GNRC_NETREG_ENTRY_INIT_PID(GNRC_NETREG_DEMUX_CTX_ALL,
                                                            sched_active_pid);
    gnrc_netreg_register(GNRC_NETTYPE_UNDEF, &me_reg);

    msg_t msg;
    while(1) {
        if(msg_receive(&msg) != 1) {
            LOG_ERROR("Unable to receive message\n");
            continue;
        }
        switch(msg.type) {
            case GNRC_NETAPI_MSG_TYPE_RCV:
                pkt = msg.content.ptr;
                _recv_handle_pkt(pkt);
            break;
        }
    }
    return NULL;
}






char recv_thread_stack[1536];

int main(void)
{
    gnrc_netif_t *netif = NULL;

    while ((netif = gnrc_netif_iter(netif))) {
        iface = netif->pid;
        DEBUG("Using network interface: %u\n", iface);
    }
    recv_logger_init(&recv_logger);

    harmonic_dedup_cache_clear(
        &harmonic_relay_dedup_cache
    );

    thread_create(recv_thread_stack, sizeof(recv_thread_stack),
                  THREAD_PRIORITY_MAIN + 1, THREAD_CREATE_STACKTEST,
                  recv_thread, NULL, "recv_thread");

    char line_buf[SHELL_DEFAULT_BUFSIZE];
    shell_run(shell_commands, line_buf, SHELL_DEFAULT_BUFSIZE);
    return 0;
}
