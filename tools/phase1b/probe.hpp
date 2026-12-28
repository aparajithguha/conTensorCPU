#pragma once
#include "ggml.h"
#include <cstdint>
#include <cstring>

// Single CPU graph at a time. Change modes only between synchronized calls.
// Only worker zero writes counters. No extra barriers in the timed path.
struct Probe {
    int mode = 0; // 0 upstream, 1 attention, 2 packing, 3 packing with upstream batches, 4 as 2 plus word-table shortcut
    bool profile = false;
    int attention = 0, packed = 0, gemv = 0, shortcut = 0, width = 0;
    int history = 0, experts = 0, shared = 0;
    int64_t expert_us = 0, projection_us = 0, history_us = 0;
    int64_t unique = 0, selections = 0, shared_bytes = 0, expert_bytes = 0;

    // Read the routing indices before graph storage can be reused. Count each
    // expert matrix separately (gate/up/down need the same set of experts).
    void observe(const ggml_tensor * node, int64_t us) {
        const auto * w = node->src[0];
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            history++;
            history_us += us;
        } else if (node->op == GGML_OP_MUL_MAT_ID) {
            experts++;
            expert_us += us;
            const auto * ids = node->src[2];
            GGML_ASSERT(ids->type == GGML_TYPE_I32 && w->ne[2] <= 512);
            bool seen[512] = {};
            int distinct = 0;
            for (int t = 0; t < ids->ne[1]; ++t) {
                for (int j = 0; j < ids->ne[0]; ++j) {
                    int32_t id;
                    memcpy(&id, (const char *) ids->data + t*ids->nb[1] + j*ids->nb[0], sizeof(id));
                    GGML_ASSERT(id >= 0 && id < w->ne[2]);
                    distinct += !seen[id];
                    seen[id] = true;
                    selections++;
                }
            }
            unique += distinct;
            expert_bytes += ggml_nbytes(w) / w->ne[2] * distinct;
        } else if (node->op == GGML_OP_MUL_MAT && strstr(w->name, ".weight")) {
            shared++;
            projection_us += us;
            shared_bytes += ggml_nbytes(w);
        }
    }
};
extern Probe phase1b;
