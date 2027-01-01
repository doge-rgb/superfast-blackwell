#pragma once

#include "sf_kernels.cuh"

namespace sf {

struct MtpKvCell;

// The MTP layer consumes (target HC residual at t, token at t+1). Its KV
// history cannot be reconstructed from the 2048-dimensional sampling vector.
class NativeMtp {
public:
    static constexpr int kMaxDepth = 8;
    struct Prediction {
        int32_t tokens[kMaxDepth]{};
        float log_p[kMaxDepth]{};
    };

    bool init(const BasaltPack& pack, ModelWeights& weights, int window,
              cudaStream_t stream, std::string& err);
    void attach(const kernels::GemmWeightCache* cache, void* ws) { cache_ = cache; ws_ = ws; }
    void shutdown();
    bool enabled() const { return scratch_ != nullptr; }
    bool begin_slot(int id, int max_cells, std::string& err);
    void end_slot(int id);

    // Submit each target chunk with unshifted pointers to its first token.
    // prompt_size is the next checkpoint cut (or final prompt length).
    int prefill_start(int prompt_size) const {
        return prompt_size > window_ ? prompt_size - window_ : 0;
    }
    bool prefill(int id, const float* residuals, const int32_t* tokens,
                 int pos0, int rows, int prompt_size, const int32_t* d_tokens = nullptr);
    bool save_checkpoint(int cache_slot, int id, int length);
    bool restore_checkpoint(int id, int cache_slot, int length);
    void clear_checkpoint(int cache_slot);

    // Hybrid tape. Only single-stream drafts append the root. All pointers are device addresses stable across
    // replays. The slot, committed length and anchor come from the draft input.
    bool emit_root(const int32_t* d_slot, const int32_t* d_past, const int32_t* d_anchor,
                   float* d_mixed, int pending_n = 0);
    // The verification meta supplies the actual token of each accepted child.
    // n_keep and root_appended are part of the graph key. Advance the host
    // counter once per successful submission (including replays).
    // When defer=true, stages accepted rows into Scratch::pending_* instead of running append(),
    // allowing the next single-stream emit_root() to fuse Commit+Root into one weight pass!
    bool emit_commit(const kernels::CommitSlice* d_slice, const float* d_R,
                     const int32_t* d_accepted, const int32_t* d_token_ids,
                     int n_keep, bool root_appended = true, bool defer = false);
    void mark_committed(int id, int new_past) { slots_[id].written = new_past - 1; }
    void set_pending(int id, int count) { pending_slot_ = count > 0 ? id : -1; pending_count_ = count > 0 ? count : 0; }
    void clear_pending() { pending_slot_ = -1; pending_count_ = 0; }
    bool has_pending() const { return pending_count_ > 0; }
    int pending_for(int id) const { return pending_slot_ == id ? pending_count_ : 0; }
    bool flush_pending();

    bool propose(int id, int past, int32_t anchor, int depth,
                 const int32_t* context, Prediction& output);
    // Advance only through the selected target path. Speculative positions in
    // the ring are overwritten before they can become visible to attention.
    bool commit(int id, int past, int32_t anchor, const float* residuals,
                const int32_t* rows, const int32_t* emitted, int count);

private:
    struct Slot {
        MtpKvCell* kv = nullptr;
        float* tail = nullptr;
        int capacity = 0;
        int written = -1;
    } slots_[kMaxBatchRunning]{};
    // Prefix cache indices follow the active slots in the engine pool.
    Slot checkpoints_[kMaxBatchRunning + 32]{};
    struct Scratch;
    Scratch* scratch_ = nullptr;
    void* hc8_buf_ = nullptr;
    int pending_slot_ = -1;
    int pending_count_ = 0;
    int window_ = 0;
    const ModelWeights* model_ = nullptr;
    const kernels::GemmWeightCache* cache_ = nullptr;
    void* ws_ = nullptr;
    cudaStream_t stream_ = nullptr;

    // Dense Qwen MTP uses a full causal attention window, no sparse indexer.
    const float *norm_e_ = nullptr, *norm_h_ = nullptr, *norm_q_ = nullptr, *norm_k_ = nullptr;
    const uint8_t* experts_ = nullptr;
    HcWeights attn_, mlp_, output_;
    LinearWeight fc_e_, fc_h_, q_, k_, v_, o_, router_, shared_gate_, gate_, up_, down_;

    void append(const Slot* slot, const float* residuals, const int32_t* tokens,
                int first, int n, bool with_query = false, const void* cursor_override = nullptr);
    void forward(const Slot* slot, int cell, const float* residuals, const int32_t* token,
                 float* output, int n_rows = 1, const void* cursor_override = nullptr);
};

} // namespace sf
