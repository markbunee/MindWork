"""
RAG查询脚本
直接加载已构建的向量数据库进行快速查询，无需重新embedding
"""

import os
from pathlib import Path
from typing import List
from typing_extensions import TypedDict

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import ZhipuAIEmbeddings
from langgraph.graph import START, StateGraph
from langchain import hub

# 智谱AI导入
from langchain_community.chat_models import ChatZhipuAI


class RAGQuerySystem:
    """RAG查询系统"""
    
    def __init__(self, vector_db_path: str = "vector_db/faiss_db"):
        self.vector_db_path = Path(vector_db_path)
        
        self.setup_environment()
        self.setup_llm()
        self.setup_embeddings()
        self.load_vector_store()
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
    
    def load_vector_store(self):
        """加载向量数据库"""
        if not self.vector_db_path.exists():
            raise FileNotFoundError(
                f"向量数据库目录不存在: {self.vector_db_path}\n"
                f"请先运行 build_vector_db.py 构建向量数据库"
            )
        
        print(f"📂 正在加载向量数据库: {self.vector_db_path}")
        
        try:
            self.vector_store = FAISS.load_local(
                str(self.vector_db_path), 
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            
            # 获取数据库信息
            doc_count = self.vector_store.index.ntotal if hasattr(self.vector_store, 'index') else "未知"
            print(f"✅ 向量数据库加载成功，包含 {doc_count} 个文档块")
            
        except Exception as e:
            raise RuntimeError(f"加载向量数据库失败: {e}")
    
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
        
        print("✅ RAG查询系统初始化完成")
    
    def query(self, question: str, show_context: bool = True):
        """查询RAG系统"""
        print(f"\n🔍 用户问题: {question}")
        print("=" * 60)
        
        # 执行RAG查询
        result = self.graph.invoke({"question": question})
        
        # 显示检索到的相关文档（可选）
        if show_context:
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
            
            print("\n" + "=" * 60)
        
        # 显示AI回答
        print("🤖 AI回答:")
        print("-" * 40)
        print(result["answer"])
        
        return result
    
    def batch_query(self, questions: List[str]):
        """批量查询"""
        print(f"🔄 开始批量查询，共 {len(questions)} 个问题")
        print("=" * 80)
        
        results = []
        for i, question in enumerate(questions, 1):
            print(f"\n📝 问题 {i}/{len(questions)}")
            result = self.query(question, show_context=False)
            results.append(result)
            print("=" * 80)
        
        return results
    
    def interactive_mode(self):
        """交互式查询模式"""
        print("\n💬 进入交互模式，输入 'quit' 或 'exit' 退出:")
        print("提示：输入 'help' 查看可用命令")
        
        while True:
            try:
                user_input = input("\n请输入您的问题: ").strip()
                
                if user_input.lower() in ['quit', 'exit', '退出', 'q']:
                    print("👋 感谢使用操作手册RAG系统！")
                    break
                
                if user_input.lower() in ['help', '帮助', 'h']:
                    print("\n📖 可用命令:")
                    print("  - 直接输入问题进行查询")
                    print("  - 'help' 或 'h': 显示帮助信息")
                    print("  - 'quit' 或 'exit' 或 'q': 退出程序")
                    continue
                
                if not user_input:
                    print("❌ 请输入有效的问题")
                    continue
                
                self.query(user_input)
                
            except KeyboardInterrupt:
                print("\n\n👋 程序被用户中断，感谢使用！")
                break
            except Exception as e:
                print(f"❌ 查询过程中出现错误: {e}")


def main():
    """主函数"""
    print("🚀 操作手册RAG查询系统")
    print("=" * 60)
    
    try:
        # 初始化RAG查询系统
        rag_system = RAGQuerySystem()
        
        # 预设测试问题
        test_questions = [
            "Keithley 4200A-SCS设备有什么功能？",
            "如何解决测试电流偏小的问题？",
            "PMU模块的作用是什么？",
            "设备开机时需要注意什么安全事项？",
            "如何生成超短脉冲？",
            "4200设备如何进行自检？"
        ]
        
        print("\n🎯 运行预设测试问题...")
        rag_system.batch_query(test_questions)
        
        # 进入交互模式
        rag_system.interactive_mode()
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("\n💡 解决方案:")
        print("1. 确保 data/ 目录下有操作手册文档")
        print("2. 运行 python build_vector_db.py 构建向量数据库")
        print("3. 再次运行此查询脚本")
        
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")


if __name__ == "__main__":
    main()
