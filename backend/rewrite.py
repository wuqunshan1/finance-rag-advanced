from openai import OpenAI

from backend.config import OPENAI_API_KEY, OPENAI_CHAT_MODEL

SYSTEM_PROMPT = """你负责把多轮对话里的追问改写成一句能独立检索的问题。
规则：
1. 根据对话历史补全省略的公司、指标、年份等信息。
2. 追问里明确说出的内容优先于历史，例如追问换了年份，就用新的年份。
3. 不要回答问题，也不要加入历史和追问里都没有的信息。
4. 如果问题本身已经完整，原样返回。
5. 使用追问的语言，只输出改写后的问题。"""


def build_messages(question: str, history: list[dict]) -> list[dict]:
    turns = "\n".join(f'用户: {t.get("question", "")}\n助手: {t.get("answer", "")}' for t in history[-3:])
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"对话历史：\n{turns}\n\n追问：{question}"},
    ]


class QuestionRewriter:
    def __init__(self, client=None) -> None:
        self.client = client

    def rewrite(self, question: str, history: list[dict] | None) -> str:
        """没有历史就直接返回原问题，不调用模型。"""
        if not history:
            return question
        if self.client is None:
            self.client = OpenAI(api_key=OPENAI_API_KEY)
        response = self.client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=build_messages(question, history),
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip() or question
