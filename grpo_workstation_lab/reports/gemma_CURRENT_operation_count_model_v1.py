"""Pure integer counts from SMALL config/ROOT shape JSON; never imports torch.

Counts are logical matrix operations, explicit DMA bytes and source storage sizes.
They are not measured performance, GPU instruction counts or a complete cycle roof.
Checkpoint replay, cache misses and actual NCCL transports remain separate inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path


def link(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def topology(config):
    c = config["text_config"]
    assert (c["num_hidden_layers"], c["hidden_size"], c["intermediate_size"],
            c["num_attention_heads"], c["num_key_value_heads"], c["num_global_key_value_heads"],
            c["head_dim"], c["global_head_dim"], c["sliding_window"], c["vocab_size"]) == (
                60, 5376, 21504, 32, 16, 4, 256, 512, 1024, 262144)
    assert c["attention_k_eq_v"] and c["num_kv_shared_layers"] == 0
    assert not c["enable_moe_block"] and c["hidden_size_per_layer_input"] == 0
    layers = []
    for kind in c["layer_types"]:
        local = kind == "sliding_attention"
        d, kv = (256, 16) if local else (512, 4)
        q, k, v = 32*d, kv*d, kv*d if local else 0
        h, f = 5376, 21504
        physical = [(q,h), (k,h), (h,q), (f,h), (f,h), (h,f)]
        if local: physical.append((v,h))
        lora = [(32,h), (q,32)] + ([(32,h), (v,32)] if local else [])
        layers.append({"local":local, "d":d, "kv":kv, "q":q, "k":k, "v":v,
            "physical":physical, "lora":lora,
            "qkv_group":(q+2*k)*h, "mlp":3*f*h,
            "native_FW_dot_weights":(3 if local else 2)*(q+2*k)*h + h*q + 5*f*h})
    assert len(layers) == 60 and sum(x["local"] for x in layers) == 50
    p = sum(n*k for x in layers for n,k in x["physical"])
    a = sum(n*k for x in layers for n,k in x["lora"])
    packed = sum((x["qkv_group"] + 5376*x["q"] + x["mlp"])*9//16 for x in layers)
    assert (p*2, a, packed) == (58573455360, 43827200, 16535715840)
    return layers, p, a, packed


def attention(s, window):
    tiles = [(i,min(i+1024,s)) for i in range(0,s,1024)]
    spans = [(b-a,b-(0 if window is None else max(0,a-window+1))) for a,b in tiles]
    allowed = s*(s+1)//2 if window is None or s <= window else window*s-window*(window-1)//2
    return {"allowed_edges_per_head":allowed, "rectangle_edges_per_head":sum(m*l for m,l in spans),
            "key_span_sum":sum(l for m,l in spans), "query_tiles":len(tiles)}


def case(row, layers, p, a, packed):
    s, t = row["decoder_sequence_tokens"], row["action_tokens"]
    assert s == row["combined_tokens"] and s >= 2 and t >= 1
    c = (s+1023)//1024
    g, l = attention(s,None), attention(s,1024)
    rect_hd = 10*32*512*g["rectangle_edges_per_head"] + 50*32*256*l["rectangle_edges_per_head"]
    edge_hd = 10*32*512*g["allowed_edges_per_head"] + 50*32*256*l["allowed_edges_per_head"]
    fw_weights = sum(x["native_FW_dot_weights"] for x in layers)
    first = layers[0]; skipped = (first["q"]+first["k"]+first["v"])*5376
    # Frozen embedding/norm output does not require input-grad: first q/k/v
    # frozen-base VJPs are skipped, while their trainable LoRA still differentiates.
    frozen_bw = 2*s*(p-skipped)
    qv = sum((x["q"]+x["v"])*5376 for x in layers) - (first["q"]+first["v"])*5376
    ko = sum(x["k"]*5376 + 5376*x["q"] for x in layers) - first["k"]*5376
    mlp = sum(x["mlp"] for x in layers)
    kv_d2h = 32768*(10*g["key_span_sum"] + 50*l["key_span_sum"])
    q_d2h = (10*32*512 + 50*32*256)*s*2
    return {"S":s, "T":t, "chunks1024":c, "head_chunks128":(t+127)//128,
        "frozen_native_direct_FW_BF16_dot_FLOPs":2*s*fw_weights,
        "frozen_dense_input_VJP_BF16_dot_FLOPs":frozen_bw,
        "LoRA_direct_FW_BF16_dot_FLOPs":2*s*a,
        "LoRA_BW_BF16_dot_FLOPs":4*s*a-4*s*32*5376,
        "head_direct_FW_BF16_dot_FLOPs":2*t*5376*262144,
        "head_input_VJP_BF16_dot_FLOPs":2*t*5376*262144,
        "head_checkpoint_replay_BF16_dot_FLOPs":2*t*5376*262144,
        "attention_FW_logical_FP32_rectangle_dot_FLOPs":4*rect_hd,
        "attention_V8_inner_replay_logical_FP32_rectangle_dot_FLOPs":4*rect_hd,
        "attention_efficient_BW_nominal_logical_FP32_rectangle_dot_FLOPs":10*rect_hd,
        "attention_FW_plus_BW_mathematical_active_edge_dot_FLOPs":12*edge_hd,
        "direct_native_FW_calls_excluding_replay":290*c+120,
        "attention_backward_complete_inner_calls":60*8*c,
        "attention_forward_SDPA_calls_excluding_replay":60*4*c,
        "attention_KV_gradient_D2H_bytes":kv_d2h,
        "attention_Q_gradient_D2H_bytes":q_d2h,
        "attention_final_gradient_H2D_bytes":2048000*s,
        "attention_CPU_KV_additions":kv_d2h//4,
        "attention_CPU_KV_add_logical_read_write_bytes":3*kv_d2h,
        "shared_dense_VJP_H2D_uncached_bytes":2*(c*qv + ko + c*mlp),
        "shared_dense_VJP_H2D_ideal_MLP_cache_bytes":2*(c*qv + ko + mlp),
        "shared_prepared_FW_H2D_unique_group_minimum_bytes":packed,
        "MLP_FP32_GELU_product_elements_direct_FW":60*21504*s,
        "norm_activation_elements_direct_FW":2319616*s,
        "head_FP32_log_softmax_elements_direct_FW":t*262144,
        "global_rectangle_edges_per_head":g["rectangle_edges_per_head"],
        "local_rectangle_edges_per_head":l["rectangle_edges_per_head"],
        "global_active_edges_per_head":g["allowed_edges_per_head"],
        "local_active_edges_per_head":l["allowed_edges_per_head"]}


def estimate(config, shapes):
    layers,p,a,packed=topology(config)
    rows=shapes["real_rows"]+shapes["actual_nonreal_padding_rows"]
    assert len(rows)==144 and sum(x["real"] for x in rows)==140
    assert [x["flat_call_index"] for x in rows]==list(range(144))
    assert all((x["rank"],x["round"])==(i%6,i//6) for i,x in enumerate(rows))
    values=[case(x,layers,p,a,packed) for x in rows]
    keys=list(values[0]);totals={k:sum(v[k] for v in values) for k in keys}
    assert (totals["S"],totals["T"])==(715985,48242)
    padded=lambda dims:sum(6*((n+5)//6)*k for n,k in dims)
    padded_dense=sum(padded(x["physical"]) for x in layers)
    padded_lora=sum(padded(x["lora"]) for x in layers)
    norm=4*60*5376 + 2*(50*256+10*512) + 5376
    norm_padded=4*60*5376 + 2*(50*258+10*516) + 5376
    old_gather=2*(padded_dense+padded_lora+norm_padded)
    fast_gather=2*(padded_lora+norm_padded)
    return {"kind":"gemma_CURRENT_exact_source_operation_counts_v1", "performance_qualification":False,
        "convention":"FMA=2 FLOPs, dense/no sparsity; mathematical counts are not instruction counters",
        "topology":{"decoder_layers":60,"config_FSDP_wrappers":61,"local_layers":50,"global_layers":10,
            "physical_frozen_projections":410,"LoRA_projections":110,"LoRA_elements":a,
            "frozen_dense_elements":p,"frozen_dense_BF16_bytes":2*p,"prepared240_bytes":packed,
            "tied_embedding_head_BF16_bytes_per_GPU":2*5376*262144,
            "native_direct_FW_dot_weight_coefficient":sum(x["native_FW_dot_weights"] for x in layers),
            "norm_parameter_elements":norm},
        "scheduled_totals":totals,
        "per_rank_totals":{str(r):{k:sum(v[k] for x,v in zip(rows,values) if x["rank"]==r) for k in keys} for r in range(6)},
        "per_case_counts":[{"flat_call_index":x["flat_call_index"],"rank":x["rank"],"round":x["round"],**v} for x,v in zip(rows,values)],
        "FSDP_default_Shard0_BF16_source_model":{
            "scope":"Padded parameter information sizes; two unshards/case, one trainable reduce-scatter/case; actual transport bytes/algorithm and extensions need trace",
            "padded_LoRA_elements":padded_lora,"padded_norm_elements":norm_padded,
            "original_full_parameter_allgather_bytes_per_sweep":old_gather,
            "shared_ignored410_allgather_bytes_per_sweep":fast_gather,
            "trainable_reduce_scatter_input_bytes_per_sweep":2*padded_lora,
            "original_allgather_receive_information_bytes_per_rank_24rounds":old_gather*40,
            "shared_allgather_receive_information_bytes_per_rank_24rounds":fast_gather*40,
            "reduce_scatter_receive_information_bytes_per_rank_24rounds":2*padded_lora*20,
            "full_logical_optimizer_parameter_elements_one_step":a,
            "six_shards_optimizer_padded_elements_one_step":padded_lora},
        "exclusions":["Whole-layer and nested checkpoint replay counts beyond explicit V8 and selected head replay",
            "Marlin actual M/N/K padding, tiled repeated dequant loads, preparation cache misses and repacks",
            "Activation saved-tensor offload/reload and stride extents", "Pointwise/reduction/SFU physical instruction counts",
            "FSDP/NCCL transport staging and control collectives", "CPU/file/initialization/export/reload/fresh restore/teardown",
            "Native serving collection/decode and independently captured native score transport"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--shapes",type=Path,required=True)
    args=parser.parse_args()
    result=estimate(json.loads(args.config.read_text()),json.loads(args.shapes.read_text()))
    result["inputs"]={"config":link(args.config),"token_free_shapes":link(args.shapes)}
    print(json.dumps(result,indent=2,sort_keys=True))
