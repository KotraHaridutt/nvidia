import logging

from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.context import Context
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from nat.data_models.interactive import HumanPromptText
from nat.data_models.interactive import InteractionResponse

logger = logging.getLogger(__name__)


class HITLApprovalFnConfig(FunctionBaseConfig, name="retail_hitl_approval"):
    """
    This function is used to get the user's response to the prompt.
    It will return True if the user responds with 'yes', otherwise False.
    """

    prompt: str = Field(..., description="The prompt to use for the HITL function")


@register_function(config_type=HITLApprovalFnConfig)
async def hitl_approval_function(config: HITLApprovalFnConfig, builder: Builder):

    import re

    prompt = f"{config.prompt} Please confirm if you would like to proceed. Respond with 'yes' or 'no'."

    async def _arun(unused: str = "") -> bool:

        nat_context = Context.get()
        user_input_manager = nat_context.user_interaction_manager

        human_prompt_text = HumanPromptText(text=prompt, required=True, placeholder="<your response here>")
        response: InteractionResponse = await user_input_manager.prompt_user_input(human_prompt_text)
        response_str = response.content.text.lower()  # type: ignore
        selected_option = re.search(r'\b(yes)\b', response_str)

        if selected_option:
            return True
        return False

    yield FunctionInfo.from_fn(_arun,
                               description=("This function will be used to get the user's response to the prompt"))
