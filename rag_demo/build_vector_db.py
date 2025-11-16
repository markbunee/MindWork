"""
向量数据库构建脚本
用于将操作手册文档向量化并保存到本地，避免每次启动都要重新embedding
"""

import os
from pathlib import Path
from typing import List
from datetime import datetime

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_community.vectorstores import FAISS


class VectorDBBuilder:
    """向量数据库构建器"""
    
    def __init__(self, data_dir: str = "data", output_dir: str = "vector_db"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.setup_environment()
        self.setup_embeddings()
    
    def setup_environment(self):
        """设置环境变量"""
        if not os.environ.get("ZHIPUAI_API_KEY"):
            os.environ["ZHIPUAI_API_KEY"] = "ef1ac23887574045aa088ba2c31b71ae.mnrpYnikdm9FiwZf"
    
    def setup_embeddings(self):
        """设置嵌入模型"""
        self.embeddings = ZhipuAIEmbeddings(
            api_key=os.environ["ZHIPUAI_API_KEY"],
            model="embedding-3"
        )
        print("✅ 成功配置智谱AI embedding服务")
    
    def load_documents(self) -> List[Document]:
        """加载本地文档"""
        documents = []
        
        print(f"📂 正在扫描文档目录: {self.data_dir}")
        
        # 遍历data文件夹中的所有.md文件
        md_files = list(self.data_dir.glob("*.md"))
        if not md_files:
            print(f"❌ 在 {self.data_dir} 目录下未找到任何.md文件")
            return documents
        
        for file_path in md_files:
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
        
        print(f"📚 总共加载了 {len(documents)} 个文档")
        return documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """文档分块处理"""
        print("🔪 开始文档分块处理...")
        
        # 针对操作手册的特殊分隔符
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200,
            separators=[
                "\n#########",  # 主要章节分隔符
                "\n#####",     # 次级章节分隔符
                "\n###",       # 三级章节分隔符
                "\n##",        # 二级标题
                "\n#",         # 一级标题
                "\n\n",        # 段落分隔
                "\n",          # 行分隔
                " ",           # 空格分隔
                ""             # 字符分隔
            ]
        )
        
        all_splits = text_splitter.split_documents(documents)
        print(f"✅ 文档分块完成，共生成 {len(all_splits)} 个文档块")
        
        return all_splits
    
    def build_vector_store(self, documents: List[Document]) -> FAISS:
        """构建向量存储"""
        print("🔄 开始向量化处理...")
        
        vector_store = FAISS.from_documents(documents, self.embeddings)
        
        print("✅ 向量化处理完成")
        return vector_store
    
    def save_vector_store(self, vector_store: FAISS, db_name: str = "faiss_db"):
        """保存向量存储到本地文件"""
        output_path = self.output_dir / db_name
        
        print(f"💾 正在保存向量数据库到: {output_path}")
        
        try:
            vector_store.save_local(str(output_path))
            print("✅ 向量数据库保存成功")
            
            # 保存一些元信息
            info_path = self.output_dir / "db_info.txt"
            with open(info_path, 'w', encoding='utf-8') as f:
                f.write("向量数据库信息\n")
                f.write(f"创建时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"文档数量: {vector_store.index.ntotal}\n")
                f.write("嵌入模型: embedding-3\n")
                f.write(f"数据源目录: {self.data_dir}\n")
                f.write("数据库类型: FAISS\n")
                f.write(f"数据库路径: {output_path}\n")
            
            print(f"📋 数据库信息已保存到: {info_path}")
            
        except Exception as e:
            print(f"❌ 保存向量数据库失败: {e}")
            raise
    
    def build_and_save(self):
        """完整的构建和保存流程"""
        print("🚀 开始构建向量数据库...")
        print("=" * 60)
        
        # 1. 加载文档
        documents = self.load_documents()
        if not documents:
            print("❌ 没有找到任何文档，退出构建流程")
            return
        
        # 2. 分块处理
        document_chunks = self.split_documents(documents)
        
        # 3. 构建向量存储
        vector_store = self.build_vector_store(document_chunks)
        
        # 4. 保存到本地
        self.save_vector_store(vector_store)
        
        print("=" * 60)
        print("🎉 向量数据库构建完成！")
        print(f"📁 输出目录: {self.output_dir.absolute()}")
        print(f"📊 文档块数量: {len(document_chunks)}")
        print("💾 数据库文件: faiss_db/")
        print("📋 信息文件: db_info.txt")


def main():
    """主函数"""
    print("🔧 操作手册向量数据库构建工具")
    print("=" * 60)
    
    # 检查数据目录是否存在
    data_dir = Path("data")
    if not data_dir.exists():
        print(f"❌ 数据目录 {data_dir} 不存在")
        return
    
    # 创建构建器并执行构建
    builder = VectorDBBuilder()
    builder.build_and_save()


if __name__ == "__main__":
    main()
