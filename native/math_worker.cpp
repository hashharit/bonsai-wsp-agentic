#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
static void require(bool ok, const string &message) {
    if (!ok) throw runtime_error(message);
}
static vector<llama_token> tokenize(const llama_vocab *vocab,const string &text) {
    vector<llama_token> out(text.size()+32);
    int n=llama_tokenize(vocab,text.data(),text.size(),out.data(),out.size(),false,true);
    require(n>=0,"tokenization failed");
    out.resize(n); return out;
}
static string piece(const llama_vocab *vocab,int token) {
    vector<char> buf(512);
    int n=llama_token_to_piece(vocab,token,buf.data(),buf.size(),0,true);
    if(n<0) {buf.resize(-n);n=llama_token_to_piece(vocab,token,buf.data(),buf.size(),0,true);}
    require(n>=0,"detokenization failed");
    return string(buf.data(),n);
}
static string unhex(const string &text) {
    string out; require(text.size()%2==0,"bad hex");
    for(size_t i=0;i<text.size();i+=2)out.push_back(char(stoi(text.substr(i,2),nullptr,16)));
    return out;
}
static string hexstr(const string &text) {
    ostringstream out;
    for(unsigned char c:text)out<<hex<<setfill('0')<<setw(2)<<int(c);
    return out.str();
}
static void decode(llama_context *ctx,vector<llama_token> tokens,int pos,int output_from) {
    llama_batch b=llama_batch_init(tokens.size(),0,1);
    for (size_t i=0;i<tokens.size();i++) {
        b.token[i]=tokens[i];b.pos[i]=pos+i;b.n_seq_id[i]=1;
        b.seq_id[i][0]=0;b.logits[i]=int(i)>=output_from;
    }
    b.n_tokens=tokens.size();
    int rc=llama_decode(ctx,b);
    llama_batch_free(b);
    require(rc==0,"decode failed "+to_string(rc));
}
static int run(int argc,char **argv) {
    require(argc==8,"model mode input.tsv output-prefix adapter-or-minus scale max-generation");
    string mode=argv[2], prefix=argv[4]; bool collect=mode=="collect";
    require(collect || mode=="normal" || mode=="numeric","invalid mode");
    int max_gen=stoi(argv[7]);
    llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=99;
    auto *model=llama_model_load_from_file(argv[1],mp);require(model,"load model");
    auto *vocab=llama_model_get_vocab(model);
    int width=llama_model_n_embd(model),vsize=llama_vocab_n_tokens(vocab);
    require(width==5120 && vsize==248320,"unexpected model");
    auto cp=llama_context_default_params();cp.n_ctx=2048;cp.n_batch=1024;cp.n_ubatch=256;
    cp.n_threads=6;cp.n_threads_batch=6;cp.n_seq_max=1;
    cp.embeddings=collect;cp.pooling_type=LLAMA_POOLING_TYPE_NONE;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx=llama_init_from_model(model,cp);require(ctx,"load context");
    if(string(argv[5])!="-") {
        auto *adapter=llama_adapter_lora_init(model,argv[5]);require(adapter,"load LoRA");
        float scale=stof(argv[6]);require(llama_set_adapters_lora(ctx,&adapter,1,&scale)==0,"apply LoRA");
    }
    vector<int> ids; for (char c='0';c<='9';c++){auto t=tokenize(vocab,string(1,c));require(t.size()==1,"digit width");ids.push_back(t[0]);}
    ids.push_back(llama_vocab_eos(vocab));
    ofstream log(prefix+".tsv"); require(log.good(),"open trace file");
    ofstream bin;
    if(collect)bin.open(prefix+".f32",ios::binary);
    ofstream tokensfile(prefix+".ids");for(auto i:ids)tokensfile<<i<<" ";tokensfile<<"\n";
    ifstream in(argv[3]);require(in.good(),"open input");string line;
    while(getline(in,line)) {
        auto a=line.find('\t'),b=line.find('\t',a+1);require(a!=string::npos && b!=string::npos,"row");
        string id=line.substr(0,a),label=line.substr(a+1,b-a-1);
        vector<int> p=tokenize(vocab,unhex(line.substr(b+1)));int n=p.size();
        require(n>0 && n+max_gen<2048,"context");
        llama_memory_clear(llama_get_memory(ctx),true);
        auto start=Clock::now();
        if(collect) {
            vector<int> labels;
            for(char c:label){require(c>='0'&&c<='9',"label");labels.push_back(c-'0');p.push_back(ids[c-'0']);}
            labels.push_back(10);decode(ctx,p,0,n-1);
            for(int j=0;j<int(labels.size());j++){
                auto *h=llama_get_embeddings_ith(ctx,n-1+j),*l=llama_get_logits_ith(ctx,n-1+j);
                require(h&&l,"hidden state or logits missing");
                bin.write((const char*)h,width*sizeof(float));
                for(int k:ids)bin.write((const char*)(l+k),sizeof(float));
                vector<float> copy(l,l+vsize);for(int k:ids)copy[k]=-1e30f;
                float other=*max_element(copy.begin(),copy.end());bin.write((const char*)&other,sizeof(float));
                log<<id<<'\t'<<j<<'\t'<<labels[j]<<'\n';
            }
            bin.flush();
        } else {
            decode(ctx,p,0,n-1);string text;int steps=0; bool ended=false;
            for(int j=0;j<max_gen;j++){
                float *l=llama_get_logits_ith(ctx,-1);require(l,"missing logits");
                int next;
                if(mode=="normal")next=max_element(l,l+vsize)-l;
                else {
                    const int last=(j==0)?10:11;
                    next=ids[0];
                    for(int k=1;k<last;k++)if(l[ids[k]]>l[next])next=ids[k];
                }
                ++steps;
                if(llama_vocab_is_eog(vocab,next)){ended=true;break;}
                text+=piece(vocab,next);decode(ctx,{next},n+j,0);
            }
            double sec=chrono::duration<double>(Clock::now()-start).count();
            log<<id<<'\t'<<hexstr(text)<<'\t'<<steps<<'\t'<<ended<<'\t'<<sec<<'\n';
        }
        log.flush();
    }
    llama_free(ctx);llama_model_free(model);llama_backend_free();
    return 0;
}
int main(int argc,char **argv) {
    try {return run(argc,argv);} catch(const exception &e){cerr<<e.what()<<"\n";return 2;}
}
