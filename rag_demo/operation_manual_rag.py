import os
from pathlib import Path
from typing import List
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import TextLoader
from langgraph.graph import START, StateGraph
from langchain import hub

# 智谱AI导入
from langchain_community.chat_models import ChatZhipuAI
from langchain_community.embeddings import ZhipuAIEmbeddings


class OperationManualRAG:
    """操作手册RAG系统"""
    
    def __init__(self):
        self.setup_environment()
        self.setup_llm()
        self.setup_embeddings()
        self.setup_vector_store()
        self.load_documents()
        self.setup_graph()
    
    def setup_environment(self):
        """设置环境变量"""
        # Set up LangSmith tracing
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = ""
        
        # 配置智谱AI API Key
        if not os.environ.get("ZHIPUAI_API_KEY"):
            os.environ["ZHIPUAI_API_KEY"] = ""
    
    def setup_llm(self):
        """设置大语言模型"""
        self.llm = ChatZhipuAI(
            model="glm-4",
            api_key=os.environ["ZHIPUAI_API_KEY"],
            temperature=0.1,
            max_tokens=2048
        )
        print("✅ 成功配置智谱AI LLM服务")
    
    def setup_embeddings(self):
        """设置嵌入模型"""
        self.embeddings = ZhipuAIEmbeddings(
            api_key=os.environ["ZHIPUAI_API_KEY"],
            model="embedding-3"
        )
        print("✅ 成功配置智谱AI embedding服务")
    
    def setup_vector_store(self):
        """设置向量存储"""
        self.vector_store = InMemoryVectorStore(self.embeddings)
        print("✅ 成功配置向量存储")
    
    def load_documents(self):
        """加载本地文档"""
        data_dir = Path("data")
        documents = []
        
        # 遍历data文件夹中的所有.md文件
        for file_path in data_dir.glob("*.md"):
            try:
                # 使用TextLoader加载markdown文件
                loader = TextLoader(str(file_path), encoding='utf-8')
                docs = loader.load()
                
                # 为每个文档添加源文件信息
                for doc in docs:
                    doc.metadata['source'] = str(file_path)
                    doc.metadata['filename'] = file_path.name
                
                documents.extend(docs)
                print(f"✅ 成功加载文档: {file_path.name}")
                
            except Exception as e:
                print(f"❌ 加载文档失败 {file_path.name}: {e}")
        
        if not documents:
            print("❌ 未找到任何文档")
            return
        
        # 文档分块处理
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200,
            separators=["\n#########", "\n#####", "\n###", "\n##", "\n#", "\n\n", "\n", " ", ""]
        )
        
        all_splits = text_splitter.split_documents(documents)
        print(f"✅ 文档分块完成，共生成 {len(all_splits)} 个文档块")
        
        # 将文档块添加到向量存储
        self.vector_store.add_documents(documents=all_splits)
        print("✅ 文档向量化完成")
    
    def setup_graph(self):
        """设置RAG图"""
        # 定义状态
        class State(TypedDict):
            question: str
            context: List[Document]
            answer: str
        
        # 获取RAG提示模板
        self.prompt = hub.pull("rlm/rag-prompt")
        
        # 定义检索函数
        def retrieve(state: State):
            retrieved_docs = self.vector_store.similarity_search(
                state["question"], 
                k=4  # 检索前4个最相关的文档
            )
            return {"context": retrieved_docs}
        
        # 定义生成函数
        def generate(state: State):
            docs_content = "\n\n".join(doc.page_content for doc in state["context"])
            messages = self.prompt.invoke({
                "question": state["question"], 
                "context": docs_content
            })
            response = self.llm.invoke(messages)
            return {"answer": response.content}
        
        # 构建图
        graph_builder = StateGraph(State).add_sequence([retrieve, generate])
        graph_builder.add_edge(START, "retrieve")
        self.graph = graph_builder.compile()
        
        print("✅ RAG系统初始化完成")
    
    def query(self, question: str):
        """查询RAG系统"""
        print(f"\n🔍 用户问题: {question}")
        print("=" * 60)
        
        # 执行RAG查询
        result = self.graph.invoke({"question": question})
        
        # 显示检索到的相关文档
        print("📚 检索到的相关文档:")
        print("-" * 40)
        if "context" in result and result["context"]:
            for i, doc in enumerate(result["context"], 1):
                print(f"\n📄 文档片段 {i}:")
                print(f"来源: {doc.metadata.get('filename', '未知文件')}")
                print(f"内容: {doc.page_content[:200]}...")
                if len(doc.page_content) > 200:
                    print(f"(完整内容长度: {len(doc.page_content)} 字符)")
        else:
            print("❌ 未检索到相关文档")
        
        # 显示AI回答
        print("\n" + "=" * 60)
        print("🤖 AI回答:")
        print("-" * 40)
        print(result["answer"])
        
        return result


def main():
    """主函数"""
    print("🚀 启动操作手册RAG系统...")
    
    # 初始化RAG系统
    rag_system = OperationManualRAG()
    
    # 测试问题
    test_questions = [
        "Keithley 4200A-SCS设备有什么功能？",
        "如何解决测试电流偏小的问题？",
        "PMU模块的作用是什么？",
        "设备开机时需要注意什么安全事项？",
        "如何生成超短脉冲？",
        "4200设备如何进行自检？"
    ]
    
    print("\n" + "=" * 80)
    print("🎯 开始测试RAG系统...")
    print("=" * 80)
    
    # 逐个测试问题
    for question in test_questions:
        rag_system.query(question)
        print("\n" + "=" * 80)
    
    # 交互式查询
    print("\n💬 进入交互模式，输入 'quit' 退出:")
    while True:
        user_question = input("\n请输入您的问题: ").strip()
        if user_question.lower() in ['quit', 'exit', '退出']:
            print("👋 感谢使用操作手册RAG系统！")
            break
        if user_question:
            rag_system.query(user_question)


if __name__ == "__main__":
    main()
