import bs4
from langchain import hub
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict

import os
from langchain_core.vectorstores import InMemoryVectorStore

# 智谱AI导入
from langchain_community.chat_models import ChatZhipuAI
from langchain_community.embeddings import ZhipuAIEmbeddings


# Set up LangSmith tracing
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = ""


# 3 Components

# 1. LLM
# 配置智谱AI API Key
if not os.environ.get("ZHIPUAI_API_KEY"):
    # 请替换为你的智谱AI API Key
    os.environ["ZHIPUAI_API_KEY"] = ""
llm = ChatZhipuAI(
    model="glm-4",  # 使用GLM-4模型
    api_key=os.environ["ZHIPUAI_API_KEY"],
    temperature=0.1,
    max_tokens=2048
)
print("成功配置智谱AI LLM服务")

# 2. Embeddings
# 使用智谱AI embedding（国内服务，无需代理）

embeddings = ZhipuAIEmbeddings(
    api_key=os.environ["ZHIPUAI_API_KEY"],
    model="embedding-3"  # 智谱AI的embedding模型（正确的模型名称）
)
print("成功配置智谱AI embedding服务")

# 3. Vector Store
vector_store = InMemoryVectorStore(embeddings)

# Load and chunk contents of the blog as Langchain Documents (Webloader lib)
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)

# Index chunks
_ = vector_store.add_documents(documents=all_splits)

# Define prompt for question-answering
# N.B. for non-US LangSmith endpoints, you may need to specify
# api_url="https://api.smith.langchain.com" in hub.pull.
prompt = hub.pull("rlm/rag-prompt")
'''
> print(prompt)

You are an assistant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.

Question: {question}
Context: {context}
Answer: ...
'''

# Define state for application
class State(TypedDict):
    question: str
    context: List[Document]
    answer: str


# Define application steps
# 1. Retrieve relevant documents
def retrieve(state: State):
    retrieved_docs = vector_store.similarity_search(state["question"])
    return {"context": retrieved_docs}

# 2. Generate answer
def generate(state: State):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = prompt.invoke({"question": state["question"], "context": docs_content}) # Format prompt
    response = llm.invoke(messages)
    return {"answer": response.content}


# Compile application and test
graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
graph = graph_builder.compile()


# Test application
question = "什么是 autonomous agent?"
result = graph.invoke({"question": question})

print("Q:", question)
print("\n" + "="*50)
print("检索到的相关文档信息:")
print("="*50)

# 打印检索到的文档
if "context" in result and result["context"]:
    for i, doc in enumerate(result["context"], 1):
        print(f"\n📄 文档 {i}:")
        print(f"来源: {doc.metadata.get('source', '未知来源')}")
        print(f"内容预览: {doc.page_content[:200]}...")
        if len(doc.page_content) > 200:
            print(f"(完整内容长度: {len(doc.page_content)} 字符)")
        print("-" * 30)
else:
    print("未检索到相关文档")

print("\n" + "="*50)
print("AI回答:")
print("="*50)
print("A:", result["answer"])
