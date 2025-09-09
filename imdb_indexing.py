# -*- coding: utf-8 -*-
"""
IMDB CSV(description) -> SentenceTransformer embeddings -> IVF-FLAT(L2)
-> per-list files (vectors + ids only), with global id_to_genres.json for naive post-filtering.

Outputs (OUT_DIR):
- centroids.npy
- index_meta.json
- id_mapping.json
- id_to_genres.json
- dir.json
- lists/list_XXXXXX.bin    # [magic][d][M][vectors][ids]
- imdb_embeddings.npy
"""

import os
import json
import struct
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import faiss


# ---------------------------
# Config
# ---------------------------
CSV_PATH = "./dataset/movies.csv"
OUT_DIR  = "./embed_dir"
EMB_PATH = os.path.join(OUT_DIR, "imdb_embeddings.npy")

NLIST       = 1000
BATCH_SIZE  = 512
RANDOM_SEED = 123


# ---------------------------
# Helpers
# ---------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def parse_genres(s: str) -> List[str]:
    if not isinstance(s, str) or not s.strip():
        return []
    return [p.strip() for p in s.replace('/', ',').split(',') if p.strip()]

def load_imdb_df(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    required = ["imdb_title_id", "genre", "description"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Required column '{c}' not found in CSV.")

    # keep rows with all needed fields
    df = df.loc[
        (~df["imdb_title_id"].isna()) &
        (~df["genre"].isna()) &
        (~df["description"].isna()) &
        (df["description"].astype(str).str.strip() != "")
    ].copy()
    df["imdb_title_id"] = df["imdb_title_id"].astype(str)
    df["genre_list"] = [parse_genres(g) for g in df["genre"].tolist()]
    df = df.loc[df["genre_list"].map(len) > 0].copy()
    df.reset_index(drop=True, inplace=True)
    return df

def embed_descriptions(df: pd.DataFrame, emb_path: str, batch_size: int = 512) -> np.ndarray:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 필요합니다. Kaggle에서 GPU 런타임을 켜주세요.")
    model = SentenceTransformer('paraphrase-distilroberta-base-v1', device="cuda")
    model.eval()

    texts = df["description"].astype(str).tolist()
    embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        e = model.encode(
            batch, convert_to_numpy=True, batch_size=batch_size,
            show_progress_bar=True, normalize_embeddings=False
        )
        embs.append(e.astype(np.float32, copy=False))
    X = np.vstack(embs).astype(np.float32)
    ensure_dir(os.path.dirname(emb_path))
    np.save(emb_path, X)
    return X

def build_ivf_flat_l2(X: np.ndarray, nlist: int, seed: int = 123) -> faiss.IndexIVFFlat:
    d = X.shape[1]
    quant = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_L2)
    #faiss.rand.seed(seed)
    index.train(X)
    index.add(X)
    return index

def extract_centroids(index_ivf: faiss.IndexIVFFlat) -> np.ndarray:
    """
    IVF coarse centroids (nlist, d) 추출
    """
    nlist = index_ivf.nlist
    d = index_ivf.d
    centroids = np.zeros((nlist, d), dtype=np.float32)
    for i in range(nlist):
        centroids[i] = index_ivf.quantizer.reconstruct(i)
    return centroids

def assign_lists(index_ivf: faiss.IndexIVFFlat, X: np.ndarray) -> np.ndarray:
    D, I = index_ivf.quantizer.search(X, 1)
    return I.reshape(-1).astype(np.int64)

def map_ids_to_int64(ids: List[str]) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    id2int = {s: i for i, s in enumerate(ids)}
    int2id = {i: s for s, i in id2int.items()}
    arr = np.array([id2int[s] for s in ids], dtype=np.int64)
    return arr, id2int, int2id

def write_list_file(base_dir: str, lid: int, X_list: np.ndarray, ids_list: np.ndarray):
    """
    아주 단순한 리스트 파일: [magic(8) 'IVFLBIN\\0'][d(int32)][M(int64)][vectors][ids]
    """
    path = os.path.join(base_dir, "lists", f"list_{lid:06d}.bin")
    with open(path, "wb") as f:
        f.write(b"IVFLBIN\x00")
        f.write(struct.pack("<i", int(X_list.shape[1])))  # d
        f.write(struct.pack("<q", int(X_list.shape[0])))  # M
        f.write(X_list.astype(np.float32, copy=False).tobytes(order="C"))
        f.write(ids_list.astype(np.int64, copy=False).tobytes(order="C"))
    return path

def write_all_lists(
    out_dir: str, X: np.ndarray, ids: np.ndarray, list_ids: np.ndarray, nlist: int
) -> List[Dict]:
    ensure_dir(os.path.join(out_dir, "lists"))
    buckets = [[] for _ in range(nlist)]
    for i, lid in enumerate(list_ids):
        if 0 <= lid < nlist:
            buckets[lid].append(i)

    entries = []
    for lid in range(nlist):
        idxs = buckets[lid]
        if not idxs:
            # 빈 리스트도 헤더만 가진 파일로 생성(일관성 목적)
            empty = np.empty((0, X.shape[1]), dtype=np.float32)
            path = write_list_file(out_dir, lid, empty, np.empty((0,), dtype=np.int64))
            entries.append({"lid": lid, "M": 0, "file": os.path.relpath(path, out_dir)})
            continue
        X_list  = X[idxs]
        id_list = ids[idxs]
        path = write_list_file(out_dir, lid, X_list, id_list)
        entries.append({"lid": lid, "M": int(X_list.shape[0]), "file": os.path.relpath(path, out_dir)})
    return entries


# ---------------------------
# Orchestration
# ---------------------------
def main():
    print("[1/4] Load CSV")
    df = load_imdb_df(CSV_PATH)
    print(" rows:", len(df))

    print("[2/4] Build embeddings (GPU)")
    ensure_dir(OUT_DIR)
    X = embed_descriptions(df, EMB_PATH, batch_size=BATCH_SIZE)  # (N, d), float32
    print(" embeddings:", X.shape)

    imdb_ids = df["imdb_title_id"].tolist()
    genres_list = df["genre_list"].tolist()   # for naive post-filter only

    print("[3/4] Map ids, build IVF-FLAT(L2), assign lists")
    ids_int, id2int, int2id = map_ids_to_int64(imdb_ids)
    with open(os.path.join(OUT_DIR, "id_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"id2int": id2int, "int2id": int2id}, f, ensure_ascii=False, indent=2)

    # 전역 장르 매핑: naive post-filter용 (검색 단계에서 메모리로 로드해 쓰면 됨)
    id_to_genres = {imdb_id: genres_list[i] for i, imdb_id in enumerate(imdb_ids)}
    with open(os.path.join(OUT_DIR, "id_to_genres.json"), "w", encoding="utf-8") as f:
        json.dump(id_to_genres, f, ensure_ascii=False, indent=2)

    index = build_ivf_flat_l2(X, nlist=NLIST, seed=RANDOM_SEED)
    centroids = extract_centroids(index)
    np.save(os.path.join(OUT_DIR, "centroids.npy"), centroids)

    list_ids = assign_lists(index, X)
    entries = write_all_lists(OUT_DIR, X, ids_int, list_ids, nlist=NLIST)

    with open(os.path.join(OUT_DIR, "dir.json"), "w", encoding="utf-8") as f:
        json.dump({"nlist": NLIST, "dimension": int(X.shape[1]), "lists": entries}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(OUT_DIR, "index_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"type": "IVF-FLAT", "metric": "L2", "nlist": NLIST, "trained": True}, f, ensure_ascii=False, indent=2)

    print("[4/4] Done ->", OUT_DIR)

if __name__ == "__main__":
    main()

