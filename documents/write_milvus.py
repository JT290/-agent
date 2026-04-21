import multiprocessing
import os
from multiprocessing import Queue
from pathlib import Path

from documents.markdown_parser import MarkdownParser
from documents.milvus_db import MilvusVectorSave
from utils.log_utils import log


# 这个脚本采用“生产者-消费者”模式处理大量 Markdown 文件：
# 1. 一个子进程负责扫描目录、解析 Markdown、切分文本；
# 2. 另一个子进程负责从队列中取出文档块并写入 Milvus；
# 3. 主进程只负责创建队列、启动子进程并等待结束。
#
# 注意：
# 这里是“单机多进程并行”，并不是严格意义上的分布式系统。
# 它利用 multiprocessing 把“解析”和“写库”两个阶段流水线化，
# 从而减少“先全部解析完再写库”带来的等待时间。


def file_parser_process(dir_path: str, output_queue: Queue, batch_size: int = 20):
    """
    进程 1：扫描目录下的 Markdown 文件，解析后按批次放入队列。

    参数说明：
    - dir_path：Markdown 文件目录。
    - output_queue：进程间通信队列，用来把解析好的文档块交给写库进程。
    - batch_size：每攒够多少个文档块，就往队列中推送一次。

    处理流程：
    1. 扫描目标目录，找出所有 `.md` 文件；
    2. 对每个文件调用 MarkdownParser 解析并切分；
    3. 将得到的 Document 追加到当前批次缓存中；
    4. 当缓存数量达到 batch_size 时，把这一批放入队列；
    5. 所有文件处理完后，把剩余未满批次的数据也放入队列；
    6. 最后发送一个 None，通知消费者“已经没有新数据了”。
    """
    log.info(f"解析进程开始扫描目录: {dir_path}")

    # 收集目录下所有 Markdown 文件。
    # 这里只扫描当前目录，不做递归。
    md_files = [
        os.path.join(dir_path, f)
        for f in os.listdir(dir_path)
        if f.endswith(".md")
    ]

    # 如果目录里没有任何 Markdown 文件，直接发一个结束信号并返回。
    if not md_files:
        log.warning("警告：未找到任何 .md 文件")
        output_queue.put(None)
        return

    parser = MarkdownParser()
    doc_batch = []

    for file_path in md_files:
        try:
            # 解析单个 Markdown 文件，得到切分后的 Document 列表。
            docs = parser.parse_markdown_to_documents(file_path)
            if docs:
                doc_batch.extend(docs)

            # 当累计到指定批次大小后，拷贝一份送入队列，
            # 然后清空本地缓存，继续处理后续文件。
            if len(doc_batch) >= batch_size:
                output_queue.put(doc_batch.copy())
                doc_batch.clear()
        except Exception as e:
            # 单个文件失败时不终止整个任务，记录日志后继续处理剩余文件。
            log.error(f"解析失败 {file_path}: {str(e)}")
            log.exception(e)

    # 如果最后还有剩余数据，虽然不足 batch_size，也要送入队列。
    if doc_batch:
        output_queue.put(doc_batch)

    # 发送结束信号：
    # 消费者进程读到 None 后，会停止循环并退出。
    output_queue.put(None)
    log.info(f"解析完成，共处理 {len(md_files)} 个文件")


def milvus_writer_process(input_queue: Queue):
    """
    进程 2：不断从队列中取出一批 Document，并写入 Milvus。

    参数说明：
    - input_queue：由解析进程写入、当前进程读取的进程间通信队列。

    处理流程：
    1. 创建 Milvus 连接；
    2. 持续阻塞式读取队列中的数据；
    3. 如果读到的是一批文档列表，则调用 add_documents 写入；
    4. 如果读到的是 None，则说明生产者已结束，当前进程退出。
    """
    log.info("Milvus 写入进程启动...")

    mv = MilvusVectorSave()
    mv.create_connection()
    total_count = 0

    while True:
        try:
            # 阻塞读取队列：
            # 如果队列暂时为空，这里会等待，直到有新数据到来。
            datas = input_queue.get()

            # None 是约定好的“结束信号”，说明不会再有新的数据。
            if datas is None:
                break

            # 只有读取到 list 才执行写入逻辑。
            # 这里的 list 本质上是一批 Document 对象。
            if isinstance(datas, list):
                mv.add_documents(datas)
                total_count += len(datas)
                log.info(f"累计已写入 {total_count} 个文档块")
        except Exception as e:
            # 写库失败时记录日志，方便排查具体是哪一批数据出问题。
            log.error("写入数据失败")
            log.exception(e)

    log.info(f"写入进程结束，总计写入 {total_count} 个文档块")


if __name__ == "__main__":
    # 这里配置待解析的 Markdown 目录。
    # 当前仍然是原作者写死的测试路径；如果要本地跑，建议换成你自己的 md 目录。
    project_root = Path(__file__).resolve().parents[3]
    default_md_dir = project_root / "md" / "md"
    md_dir = os.getenv("MD_DIR", str(default_md_dir))

    # 队列最大容量：
    # 用于限制“解析进程”向队列中积压过多数据，避免内存无限增长。
    # 当队列满了以后，output_queue.put(...) 会阻塞，形成简单的背压机制。
    queue_maxsize = 20

    # 先在主进程中创建 Collection。
    # 这样可以保证写入进程真正开始消费数据前，Milvus 表结构已经存在。
    mv = MilvusVectorSave()
    mv.create_collection()

    # 创建进程间通信队列：
    # 解析进程负责 put，写入进程负责 get。
    docs_queue = Queue(maxsize=queue_maxsize)

    # 创建“解析进程”：
    # 负责扫描 md_dir 目录、解析 Markdown、切分文本，并分批放入队列。
    parser_proc = multiprocessing.Process(
        target=file_parser_process,
        args=(md_dir, docs_queue),
    )

    # 创建“写入进程”：
    # 负责持续从队列取数据，并写入 Milvus。
    writer_proc = multiprocessing.Process(
        target=milvus_writer_process,
        args=(docs_queue,),
    )

    # 启动两个子进程。
    # 启动后它们会并行工作：
    # 一个解析，一个写库。
    parser_proc.start()
    writer_proc.start()

    # 主进程等待两个子进程结束。
    # parser_proc 结束意味着不会再产生新数据；
    # writer_proc 结束意味着队列中的数据已经消费完毕。
    parser_proc.join()
    writer_proc.join()

    print("系统提示：所有任务完成")
