"""More languages for the zero-shot training sets: English texts of zeroshot/build_sets.py machine-translated by google/madlad400-10b-mt (Apache-2.0); the label set and the soft labels are those of the English original.
SETS=train.parquet OUT=dir PER=3000 SHARD=i NSHARD=n python zeroshot/translate_rows.py      (one GPU)  -> OUT/tr_{SHARD}.parquet
Languages (MORE): every FineWeb-2 subset with at least 40,000 documents that the v2 data does not have and MADLAD-400 has a token for, without historical languages (Latin, Ancient Greek, Ancient Hebrew, Middle High German) and without `nrm`
(a language-identification artefact in FineWeb-2) and Betawi (unknown to GlotLID, so its output could not be checked). Chosen by that rule only. The identity of the output language is checked afterwards (zeroshot/filter_rows.py)."""
import os, random, re, sys, time
# FineWeb-2 subset -> MADLAD token
MORE = dict(x.split(":") for x in """bos_Latn:bs als_Latn:sq azj_Latn:az npi_Deva:ne mkd_Cyrl:mk lvs_Latn:lv kat_Geor:ka kaz_Cyrl:kk mal_Mlym:ml isl_Latn:is glg_Latn:gl kan_Knda:kn ary_Arab:ary guj_Gujr:gu bel_Cyrl:be afr_Latn:af hye_Armn:hy khk_Cyrl:mn khm_Khmr:km
eus_Latn:eu mya_Mymr:my uzn_Latn:uz ory_Orya:or nno_Latn:nn sin_Sinh:si som_Latn:so kir_Cyrl:ky pan_Guru:pa arz_Arab:arz cym_Latn:cy tgk_Cyrl:tg gle_Latn:ga pbt_Arab:ps hau_Latn:ha ckb_Arab:ckb mlt_Latn:mt kmr_Latn:ku amh_Ethi:am lao_Laoo:lo ltz_Latn:lb
fry_Latn:fy div_Thaa:dv epo_Latn:eo kin_Latn:rw fao_Latn:fo plt_Latn:mg asm_Beng:as snd_Arab:sd xho_Latn:xh tuk_Latn:tk hat_Latn:ht gla_Latn:gd ceb_Latn:ceb jav_Latn:jv bak_Cyrl:ba pap_Latn:pap mri_Latn:mi uig_Arab:ug tat_Cyrl:tt bod_Tibt:bo mww_Latn:hmn ydd_Hebr:yi
hif_Latn:hif zul_Latn:zu cos_Latn:co smo_Latn:sm sun_Latn:su nya_Latn:ny ibo_Latn:ig hin_Latn:hi_Latn haw_Latn:haw sot_Latn:st lus_Latn:lus sna_Latn:sn chv_Cyrl:cv roh_Latn:rm run_Latn:rn sah_Cyrl:sah tir_Ethi:ti oci_Latn:oc cnh_Latn:cnh sme_Latn:se nds_Latn:nds
oss_Cyrl:os bre_Latn:br gsw_Latn:gsw gaz_Latn:om hil_Latn:hil kal_Latn:kl""".split())


def pieces(t, m=220):
    """sentences joined up to m characters (the model was trained on sentences and drops some of a long input); -> [(piece, joiner before it)]"""
    out = []
    for line in (x.strip() for x in t.split("\n") if x.strip()):
        cur, join = "", "\n"
        for s in re.split(r"(?<=[.!?])\s+", line):
            if cur and len(cur) + len(s) > m: out.append((cur, join)); cur, join = s, " "
            else: cur = f"{cur} {s}".strip()
        out.append((cur, join))
    return out


if __name__ == "__main__":
    import pandas as pd, torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    SH, NS, PER, M = int(os.environ["SHARD"]), int(os.environ["NSHARD"]), int(os.environ["PER"]), os.environ.get("MODEL", "google/madlad400-10b-mt"); B = int(os.environ.get("BATCH", 24000)); L = [(c, t) for c, t in MORE.items() if c in os.environ.get("LANGS", c).split()][SH::NS]
    D = pd.read_parquet(os.environ["SETS"]); D = D[(D.lang == "English") & (D.label_lang == "English") & (D.intended >= 0) & D.text.str.len().between(8, 600)].reset_index(drop=True); print(len(D), "English texts;", len(L), "languages", flush=True)
    tok = AutoTokenizer.from_pretrained(M); model = T5ForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16).cuda().eval(); known = tok.get_vocab(); rows, t0 = [], time.time()
    for code, tg in L:
        assert f"<2{tg}>" in known, tg
        S = D.sample(PER, random_state=random.Random(code).randrange(2 ** 31)); P = [(i, k, p, j) for i, t in zip(S.index, S.text) for k, (p, j) in enumerate(pieces(t))]; P.sort(key=lambda x: len(x[2])); res = {}
        b, todo = [], []
        for x in P:   # batches of similar length, at most BATCH source characters or BATCH / 62 pieces
            if b and ((len(b) + 1) * len(x[2]) > B or len(b) >= B // 62): todo.append(b); b = []
            b.append(x)
        todo.append(b)
        for b in todo:
            e = tok([f"<2{tg}> {x[2]}" for x in b], padding=True, pad_to_multiple_of=16, return_tensors="pt").to("cuda"); n = e["input_ids"].shape[1]
            with torch.no_grad(): o = model.generate(**e, max_new_tokens=min(400, 3 * n + 20), num_beams=1, do_sample=False)
            for x, r, fin in zip(b, tok.batch_decode(o, skip_special_tokens=True), (o == tok.eos_token_id).any(1).tolist()): res.setdefault(x[0], []).append((x[1], r.strip(), x[3], fin))
        for i, r in res.items():
            r.sort(); s = D.loc[i].to_dict(); t = "".join((j if k else "") + y for k, y, j, _ in r)
            if t and all(f for *_, f in r): rows.append(dict(s, text=t, lang=code, source=s["text"]))   # an unfinished translation is a loop
        pd.DataFrame(rows).to_parquet(f"{os.environ['OUT']}/tr_{SH}.parquet"); print(code, sum(r["lang"] == code for r in rows), "of", PER, f"{time.time() - t0:.0f}s |", rows[-1]["source"][:90].replace("\n", " "), "|", rows[-1]["text"][:110].replace("\n", " "), flush=True)
    os._exit(0)
