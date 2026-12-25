from openai import OpenAI

from backend.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL


def build_prompt(question: str, contexts: list[dict], history: list[dict] | None = None) -> str:
    context_text = "\n\n".join(
        [
            f'[引用 {index}] 来源: {item["source"]}, 第 {item["page"]} 页\n{item["text"]}'
            for index, item in enumerate(contexts, start=1)
        ]
    )

    history_text = ""
    if history:
        history_text = "\n".join(
            [f'用户: {turn.get("question", "")}\n助手: {turn.get("answer", "")}' for turn in history[-3:]]
        )

    return f"""
你是一个严谨的金融文档 RAG 问答助手。

回答规则：
1. 只能根据“检索资料”回答，不要编造。
2. 如果资料不足，请说“文档中没有足够信息”。
3. 优先用中文回答，除非用户用英文提问。
4. 回答最后必须列出引用页码，格式：引用：第 x 页、第 y 页。
5. 如果不同资料互相冲突，请说明冲突。

对话历史：
{history_text or "无"}

用户问题：
{question}

检索资料：
{context_text}
""".strip()


class AnswerGenerator:
    def __init__(self) -> None:
        self.client = OpenAI(api_key=OPENAI_API_KEY)

    def answer(self, question: str, contexts: list[dict], history: list[dict] | None = None) -> str:
        response = self.client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "你是金融文档问答助手，必须基于检索资料回答并给出引用页码。",
                },
                {
                    "role": "user",
                    "content": build_prompt(question, contexts, history),
                },
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""
