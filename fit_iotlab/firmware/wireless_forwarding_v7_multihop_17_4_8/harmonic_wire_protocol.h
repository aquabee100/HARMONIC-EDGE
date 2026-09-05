#ifndef HARMONIC_WIRE_PROTOCOL_H
#define HARMONIC_WIRE_PROTOCOL_H

#include <stdint.h>
#include <string.h>

#include "checksum/crc16_ccitt.h"












#define HARMONIC_FRAME_BYTES          (116u)
#define HARMONIC_HEADER_BYTES         (28u)
#define HARMONIC_APP_BYTES            (88u)

#define HARMONIC_MAGIC                (0x4548u)
#define HARMONIC_PROTOCOL_VERSION     (1u)

#define HARMONIC_FRAME_TYPE_PATH      (1u)
#define HARMONIC_FRAME_TYPE_CYCLE     (2u)

#define HARMONIC_MAX_ROUTE_HOPS       (8u)
#define HARMONIC_UNUSED_NEXT_HOP      (0xffu)


#define HOFF_MAGIC                    (0u)
#define HOFF_CRC                      (2u)
#define HOFF_VERSION                  (4u)
#define HOFF_FRAME_TYPE               (5u)
#define HOFF_SESSION_ID               (6u)
#define HOFF_TASK_ID                  (8u)
#define HOFF_COMPONENT_ID             (10u)
#define HOFF_HOP_INDEX                (11u)
#define HOFF_HOP_COUNT                (12u)
#define HOFF_USEFUL_LEN               (13u)
#define HOFF_SEQUENCE                 (14u)
#define HOFF_PACKET_COUNT             (16u)
#define HOFF_ROUTE_START              (18u)
#define HOFF_ROUTE_END                (19u)
#define HOFF_NEXT_HOP                 (20u)
#define HOFF_APPLICATION              (28u)


typedef enum {
    HARMONIC_PROTO_OK = 0,

    HARMONIC_PROTO_ERR_ARGUMENT = -1,
    HARMONIC_PROTO_ERR_SIZE = -2,
    HARMONIC_PROTO_ERR_MAGIC = -3,
    HARMONIC_PROTO_ERR_VERSION = -4,
    HARMONIC_PROTO_ERR_FRAME_TYPE = -5,
    HARMONIC_PROTO_ERR_CRC = -6,
    HARMONIC_PROTO_ERR_HOP_COUNT = -7,
    HARMONIC_PROTO_ERR_HOP_INDEX = -8,
    HARMONIC_PROTO_ERR_USEFUL_LEN = -9,
    HARMONIC_PROTO_ERR_PACKET_COUNT = -10,
    HARMONIC_PROTO_ERR_SEQUENCE = -11,
    HARMONIC_PROTO_ERR_ROUTE_END = -12,
    HARMONIC_PROTO_ERR_UNUSED_HOP = -13
} harmonic_proto_status_t;


typedef struct {
    uint8_t protocol_version;
    uint8_t frame_type;

    uint16_t session_id;
    uint16_t task_id;

    uint8_t component_id;
    uint8_t hop_index;
    uint8_t hop_count;
    uint8_t useful_len;

    uint16_t sequence;
    uint16_t packet_count;

    uint8_t route_start;
    uint8_t route_end;

    uint8_t next_hop[HARMONIC_MAX_ROUTE_HOPS];

    uint8_t application[HARMONIC_APP_BYTES];
} harmonic_frame_t;


static inline void harmonic_put_u16_le(
    uint8_t *dst,
    uint16_t value)
{
    dst[0] = (uint8_t)(value & 0xffu);
    dst[1] = (uint8_t)((value >> 8) & 0xffu);
}


static inline uint16_t harmonic_get_u16_le(
    const uint8_t *src)
{
    return (uint16_t)(
        ((uint16_t)src[0])
        |
        ((uint16_t)src[1] << 8)
    );
}


static inline int harmonic_frame_semantic_validate(
    const harmonic_frame_t *frame)
{
    unsigned int i;

    if (frame == NULL) {
        return HARMONIC_PROTO_ERR_ARGUMENT;
    }

    if (frame->protocol_version != HARMONIC_PROTOCOL_VERSION) {
        return HARMONIC_PROTO_ERR_VERSION;
    }

    if (
        frame->frame_type != HARMONIC_FRAME_TYPE_PATH
        &&
        frame->frame_type != HARMONIC_FRAME_TYPE_CYCLE
    ) {
        return HARMONIC_PROTO_ERR_FRAME_TYPE;
    }

    if (
        frame->hop_count < 1u
        ||
        frame->hop_count > HARMONIC_MAX_ROUTE_HOPS
    ) {
        return HARMONIC_PROTO_ERR_HOP_COUNT;
    }

    if (frame->hop_index >= frame->hop_count) {
        return HARMONIC_PROTO_ERR_HOP_INDEX;
    }

    if (
        frame->useful_len < 1u
        ||
        frame->useful_len > HARMONIC_APP_BYTES
    ) {
        return HARMONIC_PROTO_ERR_USEFUL_LEN;
    }

    if (frame->packet_count < 1u) {
        return HARMONIC_PROTO_ERR_PACKET_COUNT;
    }

    if (frame->sequence >= frame->packet_count) {
        return HARMONIC_PROTO_ERR_SEQUENCE;
    }

    if (
        frame->route_end
        != frame->next_hop[frame->hop_count - 1u]
    ) {
        return HARMONIC_PROTO_ERR_ROUTE_END;
    }

    for (
        i = frame->hop_count;
        i < HARMONIC_MAX_ROUTE_HOPS;
        i++
    ) {
        if (
            frame->next_hop[i]
            != HARMONIC_UNUSED_NEXT_HOP
        ) {
            return HARMONIC_PROTO_ERR_UNUSED_HOP;
        }
    }

    return HARMONIC_PROTO_OK;
}


static inline int harmonic_frame_serialize(
    const harmonic_frame_t *frame,
    uint8_t out[HARMONIC_FRAME_BYTES])
{
    uint16_t crc;
    int status;

    if (frame == NULL || out == NULL) {
        return HARMONIC_PROTO_ERR_ARGUMENT;
    }

    status = harmonic_frame_semantic_validate(frame);

    if (status != HARMONIC_PROTO_OK) {
        return status;
    }





    memset(out, 0, HARMONIC_FRAME_BYTES);

    harmonic_put_u16_le(
        &out[HOFF_MAGIC],
        HARMONIC_MAGIC
    );

    harmonic_put_u16_le(
        &out[HOFF_CRC],
        0u
    );

    out[HOFF_VERSION] =
        frame->protocol_version;

    out[HOFF_FRAME_TYPE] =
        frame->frame_type;

    harmonic_put_u16_le(
        &out[HOFF_SESSION_ID],
        frame->session_id
    );

    harmonic_put_u16_le(
        &out[HOFF_TASK_ID],
        frame->task_id
    );

    out[HOFF_COMPONENT_ID] =
        frame->component_id;

    out[HOFF_HOP_INDEX] =
        frame->hop_index;

    out[HOFF_HOP_COUNT] =
        frame->hop_count;

    out[HOFF_USEFUL_LEN] =
        frame->useful_len;

    harmonic_put_u16_le(
        &out[HOFF_SEQUENCE],
        frame->sequence
    );

    harmonic_put_u16_le(
        &out[HOFF_PACKET_COUNT],
        frame->packet_count
    );

    out[HOFF_ROUTE_START] =
        frame->route_start;

    out[HOFF_ROUTE_END] =
        frame->route_end;

    memcpy(
        &out[HOFF_NEXT_HOP],
        frame->next_hop,
        HARMONIC_MAX_ROUTE_HOPS
    );

    memcpy(
        &out[HOFF_APPLICATION],
        frame->application,
        frame->useful_len
    );





    crc = crc16_ccitt_calc(
        out,
        HARMONIC_FRAME_BYTES
    );

    harmonic_put_u16_le(
        &out[HOFF_CRC],
        crc
    );

    return HARMONIC_PROTO_OK;
}


static inline int harmonic_frame_parse(
    const uint8_t *raw,
    unsigned int size,
    harmonic_frame_t *frame)
{
    uint8_t validation[HARMONIC_FRAME_BYTES];

    uint16_t received_crc;
    uint16_t calculated_crc;

    unsigned int i;
    int status;

    if (raw == NULL || frame == NULL) {
        return HARMONIC_PROTO_ERR_ARGUMENT;
    }

    if (size != HARMONIC_FRAME_BYTES) {
        return HARMONIC_PROTO_ERR_SIZE;
    }

    if (
        harmonic_get_u16_le(
            &raw[HOFF_MAGIC]
        )
        != HARMONIC_MAGIC
    ) {
        return HARMONIC_PROTO_ERR_MAGIC;
    }





    memcpy(
        validation,
        raw,
        HARMONIC_FRAME_BYTES
    );

    received_crc = harmonic_get_u16_le(
        &validation[HOFF_CRC]
    );

    validation[HOFF_CRC] = 0u;
    validation[HOFF_CRC + 1u] = 0u;

    calculated_crc = crc16_ccitt_calc(
        validation,
        HARMONIC_FRAME_BYTES
    );

    if (calculated_crc != received_crc) {
        return HARMONIC_PROTO_ERR_CRC;
    }

    memset(
        frame,
        0,
        sizeof(*frame)
    );

    frame->protocol_version =
        raw[HOFF_VERSION];

    frame->frame_type =
        raw[HOFF_FRAME_TYPE];

    frame->session_id =
        harmonic_get_u16_le(
            &raw[HOFF_SESSION_ID]
        );

    frame->task_id =
        harmonic_get_u16_le(
            &raw[HOFF_TASK_ID]
        );

    frame->component_id =
        raw[HOFF_COMPONENT_ID];

    frame->hop_index =
        raw[HOFF_HOP_INDEX];

    frame->hop_count =
        raw[HOFF_HOP_COUNT];

    frame->useful_len =
        raw[HOFF_USEFUL_LEN];

    frame->sequence =
        harmonic_get_u16_le(
            &raw[HOFF_SEQUENCE]
        );

    frame->packet_count =
        harmonic_get_u16_le(
            &raw[HOFF_PACKET_COUNT]
        );

    frame->route_start =
        raw[HOFF_ROUTE_START];

    frame->route_end =
        raw[HOFF_ROUTE_END];

    memcpy(
        frame->next_hop,
        &raw[HOFF_NEXT_HOP],
        HARMONIC_MAX_ROUTE_HOPS
    );





    status = harmonic_frame_semantic_validate(
        frame
    );

    if (status != HARMONIC_PROTO_OK) {
        return status;
    }

    for (i = 0; i < frame->useful_len; i++) {
        frame->application[i] =
            raw[HOFF_APPLICATION + i];
    }

    return HARMONIC_PROTO_OK;
}


#endif
