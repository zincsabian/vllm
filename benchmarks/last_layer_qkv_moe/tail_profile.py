"""Measure the final decoder layer per packed batch on real weights using Nsight Systems."""
import json
import os
from pathlib import Path
import sys

import torch


class ProfileWorker:
    def setup(self):
        from vllm.models.qwen3_5.nvidia import model as native
        layer=self.model_runner.get_model().language_model.model.layers[-1]
        runner = self.model_runner
        prepare = runner.last_layer_ffn_pruner.prepare
        def note_batch(runner, batch, descriptor, dummy, ubatch):
            if self.tag is not None and not dummy:
                self.tag=f"{batch.num_tokens}x{batch.num_reqs}"
            return prepare(runner,batch,descriptor,dummy,ubatch)
        runner.last_layer_ffn_pruner.prepare=note_batch
        self.tag=None
        self.shapes=[]
        def watch(module,name):
            def start(mod,args,kwargs):
                if self.tag is None:
                    return
                tensor=args[0] if args else kwargs.get("hidden_states")
                self.shapes.append([self.tag,name,list(tensor.shape)])
                torch.cuda.nvtx.range_push("tail/"+self.tag+"/"+name)
            def stop(mod,args,out):
                if self.tag is not None:
                    torch.cuda.nvtx.range_pop()
            module.register_forward_pre_hook(start,with_kwargs=True)
            module.register_forward_hook(stop)

        watch(layer,"layer")
        watch(layer.mlp,"moe")
        watch(layer.self_attn,"attention")
        watch(layer.self_attn.o_proj,"o_proj")
        watch(layer.mlp.gate,"router")
        watch(layer.mlp.shared_expert,"shared")
        original=native.selected_attention
        def selected(attn,x,positions,indices,cu_query):
            if self.tag is None:
                return original(attn,x,positions,indices,cu_query)
            self.shapes.append([self.tag,"grouped_qgate_kv",[indices.numel(),x.shape[0]]])
            with torch.cuda.nvtx.range("tail/"+self.tag+"/attention"):
                return original(attn,x,positions,indices,cu_query)
        native.selected_attention=selected
        impl=layer.self_attn.attn.impl
        forward=impl.forward
        def attend(mod,q,k,v,*args,**kwargs):
            if self.tag is None:
                return forward(mod,q,k,v,*args,**kwargs)
            self.shapes.append([self.tag,"q_k_rows",[q.shape[0],k.shape[0]]])
            return forward(mod,q,k,v,*args,**kwargs)
        impl.forward=attend

    def mark(self, tag):
        self.tag=tag

    def report(self):
        return self.shapes


def main():
    from vllm import LLM,SamplingParams
    cases=[[128],[256],[512],[192,256,320],[256]*4,[2048],[64]*16]
    llm=LLM(model="/model",language_model_only=True,dtype="bfloat16",enforce_eager=True,
            compilation_config={"mode":0},max_model_len=2080,max_num_batched_tokens=2048,max_num_seqs=16,
            async_scheduling=False,enable_prefix_caching=False,kv_cache_memory_bytes=3*1024**3,
            worker_extension_cls="tail_profile.ProfileWorker",kernel_config={"enable_jit_warmup":False})
    params=SamplingParams(temperature=0,max_tokens=1,ignore_eos=True)
    inputs=[[{"prompt_token_ids":[200+(i*7+j)%2000 for j in range(n)]} for i,n in enumerate(case)] for case in cases]
    for prompts in inputs:
        for _ in range(3):
            llm.generate(prompts,params,use_tqdm=False)
    llm.collective_rpc("setup")
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for case,prompts in zip(cases,inputs,strict=True):
        llm.collective_rpc("mark",args=(f"{sum(case)}x{len(case)}",))
        for _ in range(12):
            llm.generate(prompts,params,use_tqdm=False)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    shapes,=llm.collective_rpc("report")
    Path(sys.argv[1]).write_text(json.dumps(shapes))


if __name__=="__main__":
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"]="0"
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"]="1"
    main()
