from openai import OpenAI
from settings import config
from utils import Document

class RAGQAEngine:
    def __init__(self, prompt_template_file_path:str, model_name:str=config["MODEL_NAME"],api_key:str=config["API_KEY"]):
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name

        with open(prompt_template_file_path, "r", encoding="utf-8") as f:
            self.prompt_template = f.read()
    
    def build_context(self,docs: list[Document])->list[str]:
        return [f"{{metadata: {doc.metadata},\n content: {doc.page_content} }}" for doc in docs]

    def build_prompt(self,query:str,docs:list[Document])->str:
        formatted_docs = self.build_context(docs)
        return self.prompt_template.format(input=query,context=formatted_docs)
    
    def _convert_history_tuples_to_messages(self, history: list[tuple[str,str]]) -> list[dict]:
        messages = []
        for user_msg, bot_msg in history:
            messages.append({"role": "user", "content": user_msg})
            messages.append({"role": "assistant", "content": bot_msg})
        return messages

    def get_answer_from_context(self,query:str, docs:list[Document], history:list[tuple[str,str]]=[] ) -> str:
        try:
            prompt = self.build_prompt(query,docs)
            if history:
                history_messages = self._convert_history_tuples_to_messages(history)
                messages = history_messages + [{"role": "user", "content": prompt}]
            else:
                messages = [{"role": "user", "content": prompt}]
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error getting answer from context: {e}")
            return ""

    def get_raw_answer(self,query:str) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "user", "content": query}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error getting raw answer: {e}")
            return ""
    
if __name__ == "__main__":
    e = RAGQAEngine(prompt_template_file_path="prompt.txt")
    docs = [Document(page_content="5G is the fifth generation mobile network.", metadata={"source": "spec1"}),
            Document(page_content="It offers faster speeds and more reliable connections.", metadata={"source": "spec2"})]
    answer = e.get_answer("What is 5G?", docs)
    print(answer)
