from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.import_processor.nodes.a_node_entry import NodeEntry
from processor.import_processor.nodes.b_node_pdf_to_md import NodePDFToMD
from processor.import_processor.nodes.c_node_md_img import NodeMDImg
from processor.import_processor.nodes.d_node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.e_node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.f_node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.g_node_import_milvus import NodeImportMilvus
from processor.import_processor.state import ImportGraphState


# wf = KBImportWorkflow()
# wf.run()
class KBImportWorkflow:
    def __init__(self, config=None):
        self._compiled_graph = None

    # 组装graph
    @property
    def graph(self):
        print("graph is creating...")
        if self._compiled_graph is None:
            self._compiled_graph = self.build_graph()
        return self._compiled_graph

    def build_graph(self):
        # 创建图
        graph_builder = StateGraph(ImportGraphState)

        # 设置图
        graph_builder.add_node("node_entry", NodeEntry())
        graph_builder.add_node("node_pdf_to_md", NodePDFToMD())
        graph_builder.add_node("node_md_img", NodeMDImg())
        graph_builder.add_node("node_document_split", NodeDocumentSplit())
        graph_builder.add_node("node_item_name_recognition", NodeItemNameRecognition())
        graph_builder.add_node("node_bge_embedding", NodeBGEEmbedding())
        graph_builder.add_node("node_import_milvus", NodeImportMilvus())

        # 设置边
        graph_builder.set_entry_point("node_entry")
        graph_builder.add_conditional_edges("node_entry",
                                            self.route_after_entry,
                                            {
                                                "node_pdf_to_md": "node_pdf_to_md",
                                                "node_md_img": "node_md_img",
                                                END: END
                                            })

        graph_builder.add_edge("node_pdf_to_md", "node_md_img")
        graph_builder.add_edge("node_md_img", "node_document_split")
        graph_builder.add_edge("node_document_split", "node_item_name_recognition")
        graph_builder.add_edge("node_item_name_recognition", "node_bge_embedding")
        graph_builder.add_edge("node_bge_embedding", "node_import_milvus")

        # 编译图
        graph = graph_builder.compile()

        return graph

    @staticmethod
    def route_after_entry(state: ImportGraphState):
        print("route_after_entry is running,判断式pdf还是md的路由...")
        if state.get("is_pdf_read_enabled"):
            return "node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "node_md_img"
        else:
            print("路由判断用户上传的文档既不是pdf又不是md，直接结束工作流...")
            return END

    def run(self, state: ImportGraphState, stream: bool = False):

        if stream:
            # return self.graph.stream(state, stream_mode="values")
            return self.graph.stream(state)
        else:
            return self.graph.invoke(state)

if __name__ == "__main__":
    # 工作流
    workflow = KBImportWorkflow()

    # 初始化参数
    init_state = {
        "import_file_path": r"E:\资料\10_掌柜智库\掌柜智库课件1015\2.资料\04-设备手册汇总\doc\H3C LA2608室内无线网关 用户手册-6W100-整本手册.pdf",
        "file_dir": r"E:\doc_test\output",
        "task_id": "test_001"
    }

    # 执行工作流
    final_state = workflow.run(init_state, stream=False)
    print(final_state)
