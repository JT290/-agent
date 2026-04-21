from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from llm_models.all_llm import llm
from tools.retriever_tools import retriever, retriever_tool

prompt = ChatPromptTemplate.from_messages([
    ('system', '你是一个智能助手，尽可能的调用工具回答用户的问题'),
    MessagesPlaceholder(variable_name='chat_history', optional=True),
    ('human', '{input}'),
    MessagesPlaceholder(variable_name='agent_scratchpad', optional=True),
])

agent = create_tool_calling_agent(llm, [retriever_tool], prompt)

executor = AgentExecutor(agent=agent, tools=[retriever_tool])

# resp1 = executor.invoke({'input': '什么是EUV光刻机？'})
#
# print(resp1)

store = {}



def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


def print_retrieval_evidence(question: str, documents: list[Document]) -> None:
    print("\n=== Retrieval Evidence ===")
    print(f"question: {question}")
    print(f"retrieved_chunks: {len(documents)}")

    for index, doc in enumerate(documents, start=1):
        metadata = doc.metadata or {}
        filename = metadata.get("filename", "unknown")
        category = metadata.get("category", "unknown")
        title = metadata.get("title", "")
        preview = doc.page_content[:220].replace("\n", " ")

        print(f"\n[{index}] filename={filename} | category={category}")
        if title:
            print(f"title={title}")
        print(f"content_preview={preview}")


agent_with_history = RunnableWithMessageHistory(
    executor,
    get_session_history,
    input_messages_key='input',
    history_messages_key='chat_history'
)

question = '什么是EUV光刻机？'
retrieved_docs = retriever.invoke(question)
print_retrieval_evidence(question, retrieved_docs)

resp2 = agent_with_history.invoke(
    {'input': question},
    config={'configurable': {"session_id": 'zs123'}}
)

print("\n=== Final Answer ===")
print(resp2)
