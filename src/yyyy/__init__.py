import os
import logging
import time

from prompt_toolkit import PromptSession, styles
from strands import Agent
from strands.agent.conversation_manager import SummarizingConversationManager
from strands.models.anthropic import AnthropicModel
from strands.models.openai import OpenAIModel
from strands.session.file_session_manager import FileSessionManager
from strands_tools import editor, file_read, file_write, shell
from streamarkdown import Stream
import yaml


def pick_model():
    with open(os.path.expanduser("~/.yyyy/config.yml"), "r") as f:
        config = yaml.safe_load(f)

    cfg = next(
        key
        for key in config.get("keys", [])
        if key["name"] == config.get("default_key")
    )

    provider = cfg.get("provider", "openai")

    if provider == "openai":
        return OpenAIModel(
            client_args={
                "api_key": cfg["api_key"],
                "base_url": cfg["base_url"],
            },
            model_id=cfg["model"],
            params={"max_tokens": cfg.get("max_tokens", 4096)},
        )

    if provider == "anthropic":
        return AnthropicModel(
            client_args={
                "api_key": cfg["api_key"],
                "base_url": cfg["base_url"],
            },
            max_tokens=cfg.get("max_tokens", 4096),
            model_id=cfg["model"],
        )


class Prompt:
    def __init__(self) -> None:
        self.session = PromptSession()

    def __call__(self):
        return self.session.prompt(
            "> ",
            multiline=True,
            style=styles.Style.from_dict({"": "#32cd32"}),
            prompt_continuation=(lambda width, *_: " " * width),
        ).strip()


class CallbackHandler:
    def __init__(self, stream) -> None:
        self.stream = stream
        self.tool_count = 0
        self.last_type = "none"

    def __call__(self, **kwargs) -> None:
        reasoningText = kwargs.get("reasoningText", False)
        data = kwargs.get("data", "")
        complete = kwargs.get("complete", False)
        tool_use = (
            kwargs.get("event", {})
            .get("contentBlockStart", {})
            .get("start", {})
            .get("toolUse")
        )

        if reasoningText:
            self.__newline("reasoningText")
            self.stream(None)
            print(f"\033[90m{reasoningText}\033[0m", end="")

        if data:
            self.__newline("data")
            self.stream(data)

        if tool_use:
            self.__newline("tool_use")
            self.tool_count += 1
            tool_name = tool_use["name"]
            self.stream(None)
            print(f"\n\033[37mTool #{self.tool_count}: {tool_name}\033[0m")

        if complete:
            self.stream(None)

    def __newline(self, current_type):
        if self.last_type != current_type:
            if self.last_type != 'none':
                print()
            self.last_type = current_type


def main() -> None:
    logging.getLogger("strands").setLevel(logging.ERROR)

    session_manager = FileSessionManager(
        session_id=time.strftime("%y%m%d_%H%M%S"),
        storage_dir=os.path.expanduser("~/.yyyy/sessions"),
    )

    stream = Stream()

    agent = Agent(
        model=pick_model(),
        tools=[editor, file_read, file_write, shell],
        conversation_manager=SummarizingConversationManager(),
        session_manager=session_manager,
        callback_handler=CallbackHandler(stream),
    )

    prompt = Prompt()

    while True:
        quest = prompt()
        print()
        agent(quest)
        stream(None)
        print()
