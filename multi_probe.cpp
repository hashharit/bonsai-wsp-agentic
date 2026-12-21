#define main original_worker_main
#include "native/math_worker.cpp"
#undef main
#include "ggml-backend.h"
#include <unordered_set>

// Multi-position trajectory feature + exact CE/logit capture for Weight-Space Training.
// Input TSV row: <id>\t<hex_prefix>\t<hex_suffix>
// Layer list CSV (e.g. l_out-56..63,ffn_out-56..63,result_norm) + vocab_ids.txt (newline-separated candidate token IDs to store exact logits + exact full-vocab logsumexp).
struct MultiCap {
    bool active = false;
    unordered_set<string> want;
    vector<pair<string, vector<float>>> captured; // each tensor flattened (ne[1] * 5120)
    int expect_rows = 0;
};

static bool observe_multi(ggml_tensor *t, bool ask, void *opaque) {
    auto &c = *static_cast<MultiCap *>(opaque);
    if (!c.active) return false;
    const char *raw = ggml_get_name(t);
    if (!raw) return false;
    bool match = c.want.count(string(raw)) > 0;
    if (ask) return match;
    if (match && t->type == GGML_TYPE_F32 && t->ne[0] == 5120 && t->ne[1] >= c.expect_rows) {
        int rows = c.expect_rows;
        vector<float> buf(rows * 5120);
        for (int r = 0; r < rows; ++r) {
            ggml_backend_tensor_get(t, buf.data() + r * 5120, r * t->nb[1], 5120 * sizeof(float));
        }
        c.captured.push_back({string(raw), std::move(buf)});
    }
    return true;
}

int main(int argc, char **argv) {
    try {
        require(argc == 6, "usage: multi_probe model prompts.tsv layers_csv_or_LATE vocab_ids.txt out_prefix");
        MultiCap cap;
        string layers_arg = argv[3];
        if (layers_arg == "ALL64") {
            for (int i = 0; i < 64; ++i) {
                cap.want.insert("l_out-" + to_string(i));
                cap.want.insert("ffn_out-" + to_string(i));
            }
            cap.want.insert("result_norm");
        } else if (layers_arg == "LATE24") {
            for (int i = 40; i < 64; ++i) {
                cap.want.insert("l_out-" + to_string(i));
                cap.want.insert("ffn_out-" + to_string(i));
            }
            cap.want.insert("result_norm");
        } else {
            stringstream ss(layers_arg);
            string item;
            while (getline(ss, item, ',')) if (!item.empty()) cap.want.insert(item);
        }

        vector<int> cand_ids;
        {
            ifstream vf(argv[4]);
            require(vf.good(), "cannot open vocab_ids.txt");
            int tid;
            while (vf >> tid) cand_ids.push_back(tid);
            require(!cand_ids.empty(), "empty vocab_ids");
        }

        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        auto *model = llama_model_load_from_file(argv[1], mp);
        require(model, "model load failed");
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = 512;
        cp.n_ubatch = 256;
        cp.n_threads = 6;
        cp.n_threads_batch = 6;
        cp.cb_eval = observe_multi;
        cp.cb_eval_user_data = &cap;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        auto *ctx = llama_init_from_model(model, cp);
        require(ctx, "context init failed");
        auto *vocab = llama_model_get_vocab(model);
        int vsize = llama_vocab_n_tokens(vocab);

        ifstream in(argv[2]);
        require(in.good(), "cannot open prompts.tsv");
        string prefix = argv[5];
        ofstream meta_t(prefix + ".tensors.tsv");
        ofstream meta_p(prefix + ".positions.tsv");
        ofstream bin_f(prefix + ".f32", ios::binary);
        ofstream bin_l(prefix + ".logits.f32", ios::binary);
        require(meta_t.good() && meta_p.good() && bin_f.good() && bin_l.good(), "output open failed");

        bool wrote_tnames = false;
        string line;
        while (getline(in, line)) {
            auto t1 = line.find('\t');
            auto t2 = line.find('\t', t1 + 1);
            require(t1 != string::npos && t2 != string::npos, "bad row");
            string pid = line.substr(0, t1);
            auto ptok = tokenize(vocab, unhex(line.substr(t1 + 1, t2 - t1 - 1)));
            auto stok = tokenize(vocab, unhex(line.substr(t2 + 1)));
            require(!ptok.empty() && !stok.empty() && stok.size() <= 192 && ptok.size() + stok.size() < 4096, "token length bounds");

            // Feed prefix + stok[:-1]; predict stok[0..M-1] from positions len(ptok)-1 .. len(ptok)+M-2
            vector<llama_token> full_pref = ptok;
            // Last token of ptok predicts stok[0], and stok[0..M-2] predict stok[1..M-1]
            llama_token last_p = full_pref.back();
            full_pref.pop_back();
            llama_memory_clear(llama_get_memory(ctx), true);
            cap.active = false;
            for (size_t j = 0; j < full_pref.size(); j += 512) {
                size_t end = min(full_pref.size(), j + 512);
                vector<llama_token> part(full_pref.begin() + j, full_pref.begin() + end);
                decode(ctx, part, int(j), int(part.size()));
            }

            vector<llama_token> eval_seq;
            eval_seq.push_back(last_p);
            for (size_t j = 0; j + 1 < stok.size(); ++j) eval_seq.push_back(stok[j]);

            int M = int(eval_seq.size());
            cap.expect_rows = M;
            cap.captured.clear();
            cap.active = true;
            decode(ctx, eval_seq, int(full_pref.size()), 0);
            cap.active = false;

            if (!wrote_tnames) {
                for (auto &kv : cap.captured) meta_t << kv.first << "\n";
                wrote_tnames = true;
            }
            for (int r = 0; r < M; ++r) {
                for (auto &kv : cap.captured) {
                    bin_f.write((const char *)(kv.second.data() + r * 5120), 5120 * sizeof(float));
                }
                float *lg = llama_get_logits_ith(ctx, r);
                require(lg, "missing logits");
                float lmax = *max_element(lg, lg + vsize);
                double lsum = 0.0;
                for (int v = 0; v < vsize; ++v) if (lg[v] > lmax - 30.0f) lsum += exp(double(lg[v] - lmax));
                float lse = float(lmax + log(lsum));
                int target_tok = stok[r];
                float target_logit = lg[target_tok];
                meta_p << pid << "\t" << r << "\t" << target_tok << "\t" << target_logit << "\t" << lse << "\n";
                vector<float> sub_l(cand_ids.size());
                for (size_t c = 0; c < cand_ids.size(); ++c) sub_l[c] = lg[cand_ids[c]];
                bin_l.write((const char *)sub_l.data(), sub_l.size() * sizeof(float));
            }
        }
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << "\n";
        return 2;
    }
}
