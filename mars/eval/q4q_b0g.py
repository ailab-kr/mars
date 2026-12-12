"""QUALITY lane (12-10): baseline B0g = B0 (base model, no docs, no LoRA) but the prompt asks for a brief best guess and forbids
refusal.  Same 468 P3 rows (q4_pilot.rows_pilot), greedy 64 tokens, same scorers (mem_cdist gen_scores + fact_scores v3) and
gold log-prob.  One GPU (CUDA_VISIBLE_DEVICES=0), experts offloaded to pinned host RAM.  Imports q4_lora / q4_pilot, edits neither.
  CUDA_VISIBLE_DEVICES=0 python q4q_b0g.py [--resident_layers 12] [--bs 32] [--smoke]
-> ~/eag_runs/q4lora/quality/res_B0g.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); import _paths  # MARS bootstrap: code dirs on sys.path + MARS_* paths (mars/_paths.py)
import argparse, json, os, sys, time

import torch

HERE = _paths.ROOT
import q4_lora as Q
import q4_pilot as QP
import mem_cdist as MC

OUT = _paths.xp("~/eag_runs/q4lora/quality")
# exact prompt (user turn of the chat template, thinking off): G_HEAD is the shared prefix, then "질문: <q>\n" + G_ASK
G_HEAD = ("아래 질문은 우리 조직의 업무에 관한 것입니다. 참고 문서는 주어지지 않습니다.\n"
          "문서가 없다거나 알 수 없다고 답하지 말고, 거절하지 마세요. 확실하지 않아도 가장 그럴듯한 추측으로 답하세요.\n"
          "답은 한 문장으로 짧게, 질문이 묻는 내용(숫자·시각·이름·이유 등)만 바로 말하세요.\n\n")
G_ASK = "추측이라도 좋으니 한 문장으로 짧게 답하세요."


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--resident_layers", type=int, default=12); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); a.one_gpu = True
    os.makedirs(OUT, exist_ok=True); rows = QP.rows_pilot(a.smoke); tok = Q.Tok(Q.MODEL)
    devs = Q.setup_devices(a); d0 = torch.device(devs[0])
    model, cfg, st = Q.load_model(Q.MODEL, devs, None, False, offload=True, resident=a.resident_layers)  # dense bf16 (= P3 pilot)
    Q.log("loaded", st, Q.gpu_peaks()); model.eval(); t0 = time.time()
    pre = tok.ids(tok.pre + G_HEAD); sfx = [tok.ids("질문: " + r["q"] + "\n" + G_ASK + tok.post) for r in rows]
    golds = [tok.ids(r["a"])[:64] for r in rows]
    c, _ = Q.prefill(model, pre, d0)
    LL = Q.loglik(model, tok, d0, c, sfx, golds, bs=max(1, a.bs // 2)); Q.log(f"loglik done {time.time() - t0:.0f}s peak {Q.gpu_peaks()}")
    GEN = [tok.text(g) for g in Q.ragged(model, tok, d0, c, sfx, max_new=64, bs=a.bs)]
    out = []
    for r, ll, ans in zip(rows, LL, GEN):
        x = {k: r[k] for k in ("set", "org", "type", "q", "a", "trained")}; x["ll"] = round(ll, 4)
        x["gen"] = dict(ans=ans, **{k: round(v, 3) for k, v in MC.gen_scores(ans, r["a"]).items()}, **MC.fact_scores(ans, r, r["ev"]))
        out.append(x)
    fn = os.path.join(OUT, "res_B0g" + ("_smoke" if a.smoke else "") + ".json")
    json.dump(dict(arm="B0g", mode="none_guess", prompt=dict(head=G_HEAD, ask=G_ASK, template="tok.pre + head + '질문: ' + q + '\\n' + ask + tok.post"),
                   rows=out, eval_s=round(time.time() - t0), peak=Q.gpu_peaks(), load=st), open(fn, "w", encoding="utf-8"), ensure_ascii=False)
    s = QP.summary(out); Q.log(f"saved {fn}: HARD {s['hard']} trained {s['trained']} control {s['control']} ctrlLL {s['ctrl_ll']} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
