# -*- coding: utf-8 -*-
"""
search 구현 참고: Billion-scale Similarity Search Using a Hybrid Indexing Approach with Advanced Filtering(ArXiv'25)
공개된 코드가 없어서, 위 논문에서 제안한 디자인(attribute와 vector ID를 관리하는 구조체)을 기반으로 구현하였음.
또한, 문제 현상을 보기 위한 소스로서, inverted lists를 순회하기 위한 multi-threading 구현은 포함되어 있지 않음.

[Hybrid Vector Search 과정]
1. coarse search: QV와 가까운 nprobe 개수 만큼의 centroid 조회(이 때, centroids array는 메모리에 상주함) -> nprobe 개의 list_id(centroid index) 반환
2. list_id를 순회하면서 아래 작업들을 수행함.
    2-1. read_list_file_with_offsets(...)  File layout: [magic(8) 'IVFLBIN\\0'][d(int32)][M(int64)][vectors float32][ids int64]
        * open() + read(8+4+8) magic(8) d(int32), M(int64)로 헤더를 읽어서 파일 유효성 검사함
        * X  = np.memmap(p, dtype=np.float32, mode="r", offset=vec_off, shape=(M, d))
        * I  = np.memmap(p, dtype=np.int64,   mode="r", offset=ids_off, shape=(M,))
        * 위와 같이 numpy memmap을 사용한 이유와 구체적인 구현/주석은 "def read_list_file_with_offsets"에 나와있음
    2-2. prefilter_mask_for_list(Il, ...)
        * Il: int64 memmap view, i=0..,M-1 인덱스를 순차적으로 접근
        * pythod dictionary int2id, it_to_genres 조회, 인덱싱 단계에서 int2id, id_to_genres를 메타데이터로 만들었음 -> id_to_genres를 이용하여 현재 벡터 ID가 filter attribute에 통과되는지 검사
        * bool 배열에 결과를 채워 넣음. filter condition에 걸린다? True else False
    2-3. Xc = np.asarray(Xl)[idx_true], Ic = np.asarray(Il)[idx_true]
        * 필터링된 행만 밀집 배열로 복사 -> True인 vector들만 materalize함 -> 보통 메모리 용량이 충분할 때, page cache에서 읽어올텐데. 그러나 메모리 용량이 충분하지 않을 경우, mmap으로 부분 매핑된
        벡터/ID가 page cache에 없을 수 있음 -> major fault로 I/O를 수행해야 함.
        * 이 실험에서 가장 핵심적인 부분: 필터링된 행들이 memmap view이 저장된 패턴(?)에 따라 복사 시간이 달라질 수 있음
            - 만약 선택된 행(벡터)들이 연속적으로 위치되어 있으면, 커널 readahead로 인접한 page들을 읽어올 것임 -> page cache hit이 높을 것임
            - 반대로, 선택된 행(벡터)들이 연속적이지 않다면(=산재되어 있다면), 커널 readahead가 읽어온 인접한 page들이 유효하지 않을 것이므로 -> page cache hit이 낮을 것임
            - 메모리가 인덱스를 모두 올릴 정도의 충분한 메모리 용량이면 위 문제는 발생되지 않음. 그러나 온-디바이스와 같이 메모리가 매우 제한적인 환경에서는 page cache hit이 벡터 검색(엄밀히 말하면, mmap 복사 비용)에
            높은 성능 영향을 미칠 것이라고 생각함(실험 motivation)
3. 거리 계산 - 거리 계산은 GPT의 도움을 받아 L2 거리 계산을 numpy library로 직접 구현하였음(FAISS는 hybrid search를 공식적으로 지원하지 않음)
4. top-k 계산

[내가 추가한 실험 메트릭]
* selected_rows: 장르 필터에 통과한 행의 개수(그 리스트 내), runs: 선택된 행들의 연속 구간 개수
* avg_run_len: selected_rows / runs -> inverted list에서 평균 얼마 정도 연속이 되느냐.
    ex. mask = 0 0 1 1 1 1 1 0 0 -> runs(1), selected rows(5) -> avg_run_len = 5 / 1 = 5, 선택된 행들이 한 번에 붙어있음(산재하지 않음)
    ex. mask = 0 1 0 1 0 1 0 1 0 -> runs(4), selected rows(4) -> avg_run_len = 4 / 4 = 1, 선택된 행들이 띄엄띄엄 있음(산재 높음)

[해야할 것들]
* page cache hit ratio를 측정해봐야함.
* filter를 제공하는 public dataset을 찾고 인덱싱을 해야함
* readahead가 진짜 맞는지 검증을 해봐야함.
"""

import os
import json
import time
import struct
import csv
from typing import Dict, List, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# --------------------------
# Config
# --------------------------
OUT_DIR       = "./embed_dir"  # 인덱스 산출물 폴더
NPROBE        = 20
TOPK          = 20
GENRE_FILTER  = "Drama"
DEVICE        = "cpu"   # faiss-cpu: 임베딩도 CPU로
NUM_QUERIES   = 10      # 필요시 100으로 변경
PAGE_SIZE     = 4096    # 페이지 크기(바이트)

# --------------------------
# I/O helpers
# --------------------------
def load_centroids(out_dir: str) -> np.ndarray:
    return np.load(os.path.join(out_dir, "centroids.npy")).astype(np.float32)

def load_dir(out_dir: str) -> List[Dict]:
    with open(os.path.join(out_dir, "dir.json"), "r", encoding="utf-8") as f:
        return json.load(f)["lists"]

def load_mappings(out_dir: str):
    with open(os.path.join(out_dir, "id_mapping.json"), "r", encoding="utf-8") as f:
        m = json.load(f)
    id2int = m["id2int"]                                  # imdb_id -> int
    int2id = {int(k): v for k, v in m["int2id"].items()}  # int -> imdb_id
    with open(os.path.join(out_dir, "id_to_genres.json"), "r", encoding="utf-8") as f:
        id_to_genres = json.load(f)                       # imdb_id -> [genres...]
    return id2int, int2id, id_to_genres

def read_list_file_with_offsets(base_dir: str, rel_path: str):
    """
    Return:
      X (memmap): (M, d) float32
      I (memmap): (M,)   int64
      meta: dict with d, M, vec_off, ids_off, row_stride_bytes
    File layout:
      [magic(8) 'IVFLBIN\\0'][d(int32)][M(int64)][vectors float32][ids int64]
    """
    p = os.path.join(base_dir, rel_path)
    with open(p, "rb") as f:
        if f.read(8) != b"IVFLBIN\x00":
            print(f"Bad magic in ")
        d  = struct.unpack("<i", f.read(4))[0] # 파일에서 4byte를 읽어 임베딩 차원(d)을 얻음
        M  = struct.unpack("<q", f.read(8))[0] # 파일에서 8byte를 읽어 inverted list 안의 벡터 개수(M)을 얻음
        vec_off  = f.tell() # Header(매직 8B + d 4B + M 8B를 읽고 난 직후 위치가 vec_off
        vec_size = M * d * 4 # vectors 총 바이크 크기 수
        ids_off  = vec_off + vec_size # ID 영역의 시작 바이트 오프셋
        ## 이렇게 구현한 이유: mmap으로 부분 vector 영역을 매핑하기 위해
        ## 한 행(벡터)의 바이트 수 = d * 4 (row_stride_bytes) -> 특정 행 i의 파일 오프셋 = vec_off + i * row_stride_bytes
    # memmap views
    X  = np.memmap(p, dtype=np.float32, mode="r", offset=vec_off, shape=(M, d))
    I  = np.memmap(p, dtype=np.int64,   mode="r", offset=ids_off, shape=(M,))
    meta = {
        "d": d,
        "M": M,
        "vec_off": vec_off,
        "ids_off": ids_off,
        "row_stride_bytes": d * 4
    }
    return X, I, meta

# --------------------------
# Search core
# --------------------------
def build_centroid_flat(C: np.ndarray) -> faiss.IndexFlatL2:
    idx = faiss.IndexFlatL2(C.shape[1])
    idx.add(C)
    return idx

def prefilter_mask_for_list(ids_int: np.ndarray,
                            int2id: Dict[int, str],
                            id_to_genres: Dict[str, List[str]],
                            genre: str) -> np.ndarray:
    mask = np.zeros(ids_int.shape[0], dtype=bool)
    for i, iid in enumerate(ids_int):
        imdb_id = int2id[int(iid)]
        if genre in id_to_genres.get(imdb_id, []):
            mask[i] = True
    return mask

def l2_distances_no_big_tmp(q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Compute ||X - q||^2 without allocating a large (M,d) temp."""
    q = q.astype(np.float32, copy=False)
    q2 = float(np.dot(q, q))
    x2 = np.einsum('ij,ij->i', X, X)
    xq = X @ q
    return x2 - 2.0 * xq + q2

# --------------------------
# Scatter metrics helpers
# --------------------------
def compute_scatter_metrics(mask_true_idx: np.ndarray,
                            vec_off: int,
                            row_stride_bytes: int,
                            page_size: int = PAGE_SIZE):
    """
    mask_true_idx: 1D int array of selected row indices within the list (ascending)
    vec_off: byte offset of the vectors region start in file
    row_stride_bytes: size of one row in bytes (d * 4)
    """
    m = mask_true_idx.size
    if m == 0:
        return {
            "selected_rows": 0,
            "runs": 0,
            "avg_run_len": 0.0,
            "pages_touched": 0,
            "useful_bytes": 0,
            "useful_ratio": 0.0
        }

    # runs: count contiguous segments (i, i+1, i+2 ...)
    runs = 1
    for i in range(1, m):
        if mask_true_idx[i] != mask_true_idx[i-1] + 1:
            runs += 1
    avg_run = m / runs

    # pages touched: starting page for each selected row
    pages = np.floor_divide(vec_off + mask_true_idx * row_stride_bytes, page_size)
    unique_pages = np.unique(pages)
    pages_touched = unique_pages.size

    # useful bytes / ratio
    useful_bytes = int(m * row_stride_bytes)
    denom = int(pages_touched * page_size)
    useful_ratio = (useful_bytes / denom) if denom > 0 else 0.0

    return {
        "selected_rows": int(m),
        "runs": int(runs),
        "avg_run_len": format(float(avg_run), ".2f"),
        "pages_touched": int(pages_touched),
        "useful_bytes": useful_bytes,
        "useful_ratio": format(float(useful_ratio), ".2f")
    }

# --------------------------
# Demo queries
# --------------------------
def make_demo_queries(n: int) -> List[str]:
    seed = [
        "A heart-wrenching family drama set in a small coastal town.",
        "A detective uncovers a conspiracy in a crime-ridden metropolis.",
        "A young musician struggles to balance love and ambition.",
        "An astronaut faces isolation on a long mission to Mars.",
        "Two estranged siblings reunite to confront their past.",
        "A war photographer returns home with haunting memories.",
        "A teacher inspires a failing class through poetry.",
        "A chef rebuilds a career after a public meltdown.",
        "A lawyer defends an innocent man against all odds.",
        "A coming-of-age tale about friendship and forgiveness.",
    ]
    if n <= len(seed):
        return seed[:n]
    out = []
    while len(out) < n:
        out.extend(seed)
    return out[:n]

# --------------------------
# Utility: round ms to 2 decimals
# --------------------------
def ms2(x: float) -> float:
    return round(float(x), 2)

# --------------------------
# Runner
# --------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load artifacts
    C = load_centroids(OUT_DIR)     # (nlist, d)
    lists = load_dir(OUT_DIR)       # [{lid,M,file}, ...]
    id2int, int2id, id_to_genres = load_mappings(OUT_DIR)

    # FAISS CPU coarse index
    coarse = build_centroid_flat(C)

    # Embedder on CPU
    model = SentenceTransformer('paraphrase-distilroberta-base-v1', device=DEVICE)
    model.eval()

    queries = make_demo_queries(NUM_QUERIES)

    # outputs
    out_jsonl = os.path.join(OUT_DIR, "per_query_metrics.jsonl")
    per_list_rows = []

    with open(out_jsonl, "w", encoding="utf-8") as jf:
        for qi, text in enumerate(queries):
            # 0) embedding
            t0 = time.perf_counter()
            q = model.encode([text], convert_to_numpy=True, normalize_embeddings=False)[0].astype(np.float32)
            t1 = time.perf_counter()

            # 1) coarse
            t_search_start = time.perf_counter()
            Dc, Ic = coarse.search(q[None, :], NPROBE)
            probe_lids = Ic[0].tolist()

            total_before = 0
            total_after  = 0
            per_list_metrics = []

            # streaming partial top-k buffers
            top_ids = []
            top_dist = []

            for lid in probe_lids:
                entry = lists[int(lid)]
                Xl, Il, meta = read_list_file_with_offsets(OUT_DIR, entry["file"])
                Ml = Xl.shape[0]
                total_before += Ml
                if Ml == 0:
                    continue

                # --- mask timing ---
                tm0 = time.perf_counter()
                mask = prefilter_mask_for_list(Il, int2id, id_to_genres, GENRE_FILTER)
                tm1 = time.perf_counter()

                # scatter metrics
                idx_true = np.flatnonzero(mask)
                scatter = compute_scatter_metrics(
                    idx_true,
                    vec_off=meta["vec_off"],
                    row_stride_bytes=meta["row_stride_bytes"],
                    page_size=PAGE_SIZE
                )

                # --- copy timing (materialize filtered arrays) ---
                tc0 = time.perf_counter()
                if idx_true.size > 0:
                    Xc = np.asarray(Xl)[idx_true]
                    Ic_sel = np.asarray(Il)[idx_true]
                else:
                    Xc = None
                    Ic_sel = None
                tc1 = time.perf_counter()

                # --- distance timing ---
                td0 = time.perf_counter()
                if Xc is not None:
                    dist = l2_distances_no_big_tmp(q, Xc)
                    total_after += Xc.shape[0]
                    # keep only partial top-k per list to reduce memory
                    if dist.shape[0] > TOPK:
                        sel = np.argpartition(dist, TOPK)[:TOPK]
                        dist = dist[sel]; Ic_sel = Ic_sel[sel]
                    top_ids.append(Ic_sel)
                    top_dist.append(dist)
                td1 = time.perf_counter()

                m = {
                    "qid": int(qi),                     # qid 먼저
                    "lid": int(lid),
                    "Ml": int(Ml),
                    "selected_rows": scatter["selected_rows"],
                    "runs": scatter["runs"],
                    "avg_run_len": scatter["avg_run_len"],
                    "pages_touched": scatter["pages_touched"],
                    "useful_bytes": scatter["useful_bytes"],
                    "useful_ratio": scatter["useful_ratio"],
                    "row_stride_bytes": meta["row_stride_bytes"],
                    "vec_off": meta["vec_off"],
                    "t_mask_ms": ms2((tm1 - tm0) * 1e3),
                    "t_copy_ms": ms2((tc1 - tc0) * 1e3),
                    "t_dist_ms": ms2((td1 - td0) * 1e3),
                }
                per_list_metrics.append(m)

            # finalize top-k across lists
            if top_ids:
                Ids = np.concatenate(top_ids)
                Dst = np.concatenate(top_dist)
                if Dst.shape[0] > TOPK:
                    sel = np.argpartition(Dst, TOPK)[:TOPK]
                    sel = sel[np.argsort(Dst[sel])]
                else:
                    sel = np.argsort(Dst)
                topk_ids = Ids[sel].tolist()
                topk_dist = Dst[sel].tolist()
            else:
                topk_ids, topk_dist = [], []

            t_search_end = time.perf_counter()

            # ----- 쿼리 단위 추가 지표 -----
            L_total = len(probe_lids)
            sum_selected = sum(m["selected_rows"] for m in per_list_metrics)
            sum_runs     = sum(m["runs"]          for m in per_list_metrics)
            L_nonempty   = sum(1 for m in per_list_metrics if m["selected_rows"] > 0)
            single_run_cnt = sum(1 for m in per_list_metrics if m["selected_rows"] > 0 and m["runs"] == 1)

            # 요청한 3가지 메트릭
            runs_per_nonempty_list = (sum_runs / L_nonempty) if L_nonempty > 0 else 0.0
            avg_run_len_query      = (sum_selected / sum_runs) if sum_runs > 0 else 0.0
            frac_single_run        = (single_run_cnt / L_nonempty) if L_nonempty > 0 else 0.0

            # 반올림
            runs_per_nonempty_list = ms2(runs_per_nonempty_list)
            avg_run_len_query      = ms2(avg_run_len_query)
            frac_single_run        = ms2(frac_single_run)

            stat = {
                "qid": qi,
                "query_text": text,
                "len_before": int(total_before),
                "len_after_prefilter": int(total_after),
                "search_time_ms": ms2((t_search_end - t_search_start) * 1e3),
                "embed_time_ms":  ms2((t1 - t0) * 1e3),
                # 쿼리 단위 보강 지표
                "lists_probed": int(L_total),
                "lists_with_selection": int(L_nonempty),
                "runs_total": int(sum_runs),
                "selected_rows_total": int(sum_selected),
                "runs_per_nonempty_list": runs_per_nonempty_list,  # ★ 요청 1
                "avg_run_len_query":      avg_run_len_query,       # ★ 요청 2
                "frac_single_run":        frac_single_run,         # ★ 요청 3
                "per_list": per_list_metrics,
                "topk_ids": topk_ids,
                "topk_dist": topk_dist
            }

            # per-query JSONL (full dict)
            jf.write(json.dumps(stat, ensure_ascii=False) + "\n")
            jf.flush()

            # per-list CSV용 행 축적 (+ 쿼리 전역 값 첨부)
            for m in per_list_metrics:
                row = dict(m)  # includes qid, lid
                row["len_before_q"] = int(total_before)
                row["len_after_pref_q"] = int(total_after)
                row["search_time_ms_q"] = stat["search_time_ms"]
                row["embed_time_ms_q"]  = stat["embed_time_ms"]
                # 요청한 쿼리 단위 지표들도 붙이기
                row["lists_probed_q"]           = int(L_total)
                row["lists_with_sel_q"]         = int(L_nonempty)
                row["runs_total_q"]             = int(sum_runs)
                row["selected_rows_total_q"]    = int(sum_selected)
                row["runs_per_nonempty_list_q"] = runs_per_nonempty_list
                row["avg_run_len_query_q"]      = avg_run_len_query
                row["frac_single_run_q"]        = frac_single_run
                per_list_rows.append(row)

            # brief console line
            print(f"[Q{qi:02d}] wrote; before={stat['len_before']}, after_pref={stat['len_after_prefilter']}, time={stat['search_time_ms']:.2f} ms")

    # save per-list CSV
    csv_path = os.path.join(OUT_DIR, "per_list_metrics.csv")
    if per_list_rows:
        # Header order (qid before lid)
        fieldnames = [
            "qid", "lid", "Ml",
            "selected_rows", "runs", "avg_run_len",
            "pages_touched", "useful_bytes", "useful_ratio",
            "row_stride_bytes", "vec_off",
            "t_mask_ms", "t_copy_ms", "t_dist_ms",
            # query-level aggregates attached to each row
            "len_before_q", "len_after_pref_q",
            "search_time_ms_q", "embed_time_ms_q",
            "lists_probed_q", "lists_with_sel_q",
            "runs_total_q", "selected_rows_total_q",
            "runs_per_nonempty_list_q", "avg_run_len_query_q", "frac_single_run_q"
        ]
        missing = [k for k in fieldnames if k not in per_list_rows[0]]
        if missing:
            fieldnames = sorted(per_list_rows[0].keys())

        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_list_rows)
        print(f"\nSaved per-list metrics CSV to: {csv_path}")
    else:
        print("\nNo per-list rows collected; CSV not written.")

    print(f"Saved per-query JSONL to: {out_jsonl}")

if __name__ == "__main__":
    main()
