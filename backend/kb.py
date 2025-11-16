from fastapi import APIRouter, Depends
from pydantic import BaseModel
from typing import List, Optional, Tuple
from dependencies.auth_dependencies import get_current_user_dependency
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from utils import llm_provider
from bs4 import BeautifulSoup
import os
import re
import json
import csv
from collections import Counter
from math import sqrt

router = APIRouter(
    prefix="/kb",
    tags=["kb"],
    dependencies=[Depends(get_current_user_dependency)]
)

KB_INDEX: List[dict] = []

class IndexRequest(BaseModel):
    path: Optional[str] = None
    exts: Optional[List[str]] = [".txt", ".md", ".json", ".html", ".htm", ".csv"]
    chunk_size: Optional[int] = 1000
    chunk_overlap: Optional[int] = 100

class QueryRequest(BaseModel):
    query: str
    k: Optional[int] = 4
    agent: Optional[str] = "classifier"
    temperature: Optional[float] = 0.2

def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())

def tf_vector(text: str) -> Counter:
    return Counter(tokenize(text))

def cosine_sim(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[t] * b[t] for t in set(a) & set(b))
    na = sqrt(sum(v * v for v in a.values()))
    nb = sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0

def read_file_text(fpath: str) -> str:
    _, ext = os.path.splitext(fpath)
    ext = ext.lower()
    try:
        if ext in [".txt", ".md", ".log"]:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        if ext == ".json":
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                obj = json.load(f)
            return json.dumps(obj, ensure_ascii=False, indent=2)
        if ext in [".html", ".htm"]:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f.read(), "html.parser")
            return soup.get_text(separator="\n")
        if ext == ".csv":
            out = []
            with open(fpath, "r", newline="", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                for row in reader:
                    out.append("\t".join(row))
            return "\n".join(out)
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""

@router.post("/index")
def index_kb(req: IndexRequest):
    raw_path = req.path or os.getenv("KB_DEFAULT_PATH") or ""
    abs_path = os.path.abspath(raw_path) if raw_path else ""
    if not abs_path or not os.path.exists(abs_path):
        return {"indexed": 0, "path": abs_path, "message": "Path_Not_Found"}

    splitter = CharacterTextSplitter(
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap
    )

    indexed = 0
    KB_INDEX.clear()

    allowed = set([e.lower() for e in req.exts or []])

    for root, _, files in os.walk(abs_path):
        for fname in files:
            _, ext = os.path.splitext(fname)
            if allowed and ext.lower() not in allowed:
                continue
            fpath = os.path.join(root, fname)
            text = read_file_text(fpath)
            if not text:
                continue
            chunks = splitter.split_text(text)
            for i, chunk in enumerate(chunks):
                KB_INDEX.append({
                    "text": chunk,
                    "meta": {"source": fpath, "chunk_id": i},
                    "tf": tf_vector(chunk)
                })
                indexed += 1

    return {"indexed": indexed, "path": abs_path}

@router.post("/query")
def query_kb(req: QueryRequest):
    if not KB_INDEX:
        return {"answer": "", "sources": [], "message": "KB_Empty"}

    q_tf = tf_vector(req.query)
    scored: List[Tuple[float, dict]] = [(cosine_sim(q_tf, item["tf"]), item) for item in KB_INDEX]
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[: max(1, req.k or 4)]

    context_blocks = []
    sources = []
    for score, item in top:
        src = item["meta"]["source"]
        cid = item["meta"]["chunk_id"]
        context_blocks.append(f"[{src}#{cid}] {item['text']}")
        sources.append({"source": src, "chunk_id": cid, "score": round(score, 4)})

    llm = llm_provider.get_llm(agent=req.agent, temperature=req.temperature)

    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content="你是一个基于外部知识库进行回答的助手。只依据提供的上下文回答，不要编造。如果上下文没有答案，就明确说明无法从知识库中找到。"),
        HumanMessage(content=f"问题：{req.query}\n\n上下文：\n" + "\n\n".join(context_blocks))
    ])

    chain = prompt | llm
    resp = chain.invoke({})
    content = resp.content if isinstance(resp.content, str) else str(resp.content)

    return {"answer": content, "sources": sources}