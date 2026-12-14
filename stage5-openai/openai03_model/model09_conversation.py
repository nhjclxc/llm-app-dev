import json

from core import model_helper


# OpenAI 的 Responses API 和 Conversations API 是两个不同层面的接口，但它们可以配合使用。
#
# 最核心的区别是：
# - Responses API：负责与模型交互，提交输入、调用模型、获取输出。
# - Conversations API：负责管理对话状态，持久化保存多轮对话中的消息和上下文。
# 可以简单理解为：
# Responses 是模型调用接口，Conversations 是对话管理接口。

# conversation 必须搭配 responses 使用，因为 conversation 的作用就是管理 responses 的会话数据

# 简单理解：Conversation 是一个会话容器，Conversation Items 是这个会话里面的具体内容。
#
# 可以类比数据库中的表结构：
# - conversations：管理会话。
# - conversations.items：管理会话中的消息、工具调用、工具执行结果等。
# 一个会话中，每一条消息都会有一个对应的 item 数据

#
#
# def test_conversation1():
#     # 会话管理
#     client = model_helper.get_openai_client()
#
#     # 创建一个会话
#     convsersation = client.conversations.create(
#         metadata={'topic': 'demo topic'},
#         items=[
#             # 这个 content 必须存在
#             {'type': 'message', 'role': 'user', 'content': 'hello conversation'}
#         ]
#     )
#     print("convsersation: ", convsersation)
#
#
#     response = client.responses.create(
#         model=model_helper.model,
#         input="What is the large language model?",
#         # 使用会话管理
#         conversation=convsersation.id
#     )
#
#     print("response: ", response.output_text)
#
#
#     response = client.responses.create(
#         model=model_helper.model,
#         input="What was the question asked last time?",
#         # 使用会话管理
#         conversation=convsersation.id
#     )
#
#     print("response2 : ", response.output_text)


"""
Conversation 使用流程

1. 创建 Conversation
    client.conversations.create()
2. 用户输入问题
    命令行获取用户输入
3. Responses API
    responses.create(conversation=conversation_id)
4. OpenAI 自动关联历史上下文
    Conversation 持久化保存消息和响应项目
5. 返回模型回答
    重复步骤 2～5，直到用户退出。
"""

from openai import OpenAI
from openai.types.conversations import Conversation

from pathlib import Path

class ConversationChat:
    """ 基于 openai Conversation API 的命令行交互式多轮聊天 """

    def __init__(self, client: OpenAI, model: str, session_file: str):

        self.client = client
        self.model = model
        self.session_file = Path(session_file)
        """ 用于保存本次会话id，便于下次恢复会话内容 """
        self.conversation_id = None
        """ 本次会话的id """


    def create_conversation(self) -> Conversation:
        """ 创建一个会话 """

        response = self.client.conversations.create(
            metadata={'topic': 'ConversationChat'},
            items=[{'type': 'message', 'role': 'user', 'content': 'init conversation'}]
        )

        self.conversation_id = response.id

        # 保存会话id 便于下次恢复
        self.save_session()

        print("会话创建成功，本次会话id：", self.conversation_id)

        return response

    def save_session(self):
        """ 保存会话id """

        # 确保路径存在
        self.session_file.parent.mkdir(parents=True, exist_ok=True)

        # 保存json数据
        self.session_file.write_text(
            json.dumps(
                {'conversation_id': self.conversation_id},
                ensure_ascii=False,
                indent=4
            )
        )

        # with open(self.session_file, 'w') as f:
        #     f.write(str(self.conversation_id))

    def load_session(self) -> bool:
        """ 恢复会话内容 """

        if not self.session_file.exists():
            print(f"会话数据恢复失败，会话数据不存在，没有找到会话文件。")
            return False

        data = json.loads(self.session_file.read_text("utf-8"))
        conversation_id = data.get('conversation_id')
        if conversation_id is None:
            print(f"会话数据恢复失败，会话数据不存在，没有找到会话id。")
            return False

        # 确认 openai 官网存在该会话
        conversation = self.client.conversations.retrieve(conversation_id)
        if conversation_id != conversation.id:
            print("会话数据恢复失败，无效的会话id")
            return False

        self.conversation_id = conversation.id

        print("会话数据恢复成功：", self.conversation_id)

        return True

    def chat(self, user_prompt: str) -> str:
        """ 向服务供应商发生chat请求 """

        response = self.client.responses.create(
            model=self.model,
            conversation=self.conversation_id,
            input=[
                {'role': 'user', 'content': user_prompt}
            ]
        )

        return response.output_text

    def show_history_messages(self):
        """ 显示当前会话的历史消息 """

        if self.conversation_id is None:
            print("会话id不存在")
            return

        response = self.client.conversations.items.list(conversation_id=self.conversation_id, limit=10, order='asc')

        # 遍历每一条消息
        for data in response.data:
            print("\n消息类型: ", data.type)
            if data.type == 'message':
                print(f"角色: {data.role}")
                for content in data.content:
                    if content.type in ('input_text', 'output_text'):
                        print(f"消息: {content.text}")

    def update_conversation(self):
        """ 更新会话metadata数据 """

        if self.conversation_id is None:
            print("会话不存在")
            return

        conversation = self.client.conversations.update(
            self.conversation_id,
            metadata={'topic': 'ConversationChat', 'app': 'llm-app-dev', 'status': 'active'}
        )

        print("Metadata 更新成功：", conversation.metadata)


    def delete_conversation(self):
        """ 删除会话状态 """

        if self.conversation_id is None:
            print("会话不存在")
            return

        result = self.client.conversations.delete(conversation_id=self.conversation_id)

        print("删除结果：", result.deleted)

        # 会话🆔置空
        self.conversation_id = None
        # 删除会话文件
        self.session_file.unlink(missing_ok=True)

    def run(self):
        """ 启动聊天 """

        if not self.load_session():
            # 加载失败，重新创建一个会话
            self.create_conversation()

        print("exit退出，history历史消息，delete删除当前会话")

        while True:
            user_input = input("请输入：").strip()
            if not user_input:
                continue

            if user_input.lower() == 'exit':
                print("退出聊天")
                break

            if user_input.lower() == 'delete':
                self.delete_conversation()
                break

            if user_input.lower() == 'history':
                self.show_history_messages()
                continue

            ai_content = self.chat(user_input)
            print("AI: ", ai_content)


if __name__ == "__main__":
    client = model_helper.get_openai_client()
    app = ConversationChat(client, model_helper.model, "../output/conversation.json")
    app.run()

