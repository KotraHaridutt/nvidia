import logging

from pydantic import Field

from nat.plugin_api import Builder
from nat.plugin_api import FunctionBaseConfig
from nat.plugin_api import FunctionInfo
from nat.plugin_api import LLMFrameworkEnum
from nat.plugin_api import register_function

logger = logging.getLogger(__name__)


class RetailSalesAgentNb5FunctionConfig(FunctionBaseConfig, name="retail_sales_agent_nb5"):
    """
    NAT function template. Please update the description.
    """
    prefix: str = Field(default="Echo:", description="Prefix to add before the echoed text.")


@register_function(config_type=RetailSalesAgentNb5FunctionConfig, framework_wrappers=[LLMFrameworkEnum.LANGCHAIN])
async def retail_sales_agent_nb5_function(config: RetailSalesAgentNb5FunctionConfig, builder: Builder):
    """
    Registers a function (addressable via `retail_sales_agent_nb5` in the configuration).
    This registration ensures a static mapping of the function type, `retail_sales_agent_nb5`, to the `RetailSalesAgentNb5FunctionConfig` configuration object.

    Args:
        config (RetailSalesAgentNb5FunctionConfig): The configuration for the function.
        builder (Builder): The builder object.

    Returns:
        FunctionInfo: The function info object for the function.
    """

    # Define the function that will be registered.
    async def _echo(text: str) -> str:
        """
        Takes a text input and echoes back with a pre-defined prefix.

        Args:
            text (str): The text to echo back.

        Returns:
            str: The text with the prefix.
        """
        return f"{config.prefix} {text}"

    # The callable is wrapped in a FunctionInfo object.
    # The description parameter is used to describe the function.
    yield FunctionInfo.from_fn(_echo, description=_echo.__doc__)
