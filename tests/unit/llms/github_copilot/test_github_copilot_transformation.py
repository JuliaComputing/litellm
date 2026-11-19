import json
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import litellm

# Import at the top to make the patch work correctly
from litellm import ModelResponse, completion
from litellm.exceptions import AuthenticationError
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig
from litellm.llms.github_copilot.common_utils import (
    DEFAULT_GITHUB_COPILOT_API_BASE,
    GetAccessTokenError,
)
from litellm.llms.github_copilot.embedding.transformation import GithubCopilotEmbeddingConfig
from litellm.llms.github_copilot.responses.transformation import GithubCopilotResponsesAPIConfig


@pytest.mark.parametrize("api_key", [None, "", "   ", "caller-token"])
@pytest.mark.parametrize("env_base", [None, "https://env.example/v1"])
@pytest.mark.parametrize("api_base", [None, "https://explicit.example/v1"])
def test_caller_keys_do_not_use_saved_accounts_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_key: str | None,
    env_base: str | None,
    api_base: str | None,
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    if env_base is None:
        monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    else:
        monkeypatch.setenv("GITHUB_COPILOT_API_BASE", env_base)
    saved_token: Final = f"saved-{tmp_path.name}"
    (tmp_path / "access-token").write_text(saved_token)
    saved_base: Final = "https://api.tenant.githubcopilot.com"
    caller_key_present: Final = bool(api_key and api_key.strip())
    expected_base: Final = api_base or (
        (env_base or DEFAULT_GITHUB_COPILOT_API_BASE) if caller_key_present else saved_base
    )
    with respx.mock(assert_all_called=False) as http:
        discovery: Final = http.get("https://api.github.com/copilot_internal/user").respond(
            json={"endpoints": {"api": saved_base}}
        )
        assert GithubCopilotConfig().get_openai_compatible_provider_info(
            model="test-model", api_base=api_base, api_key=api_key, custom_llm_provider="github_copilot"
        ) == (expected_base, api_key if caller_key_present else saved_token, "github_copilot")
        assert GithubCopilotEmbeddingConfig().get_complete_url(
            api_base=api_base, api_key=api_key, model="test-model", optional_params={}, litellm_params={}
        ) == f"{expected_base}/embeddings"
        assert GithubCopilotResponsesAPIConfig().get_complete_url(
            api_base=api_base, litellm_params={"api_key": api_key}
        ) == f"{expected_base}/responses"
    assert discovery.called == (not api_base and not caller_key_present)


@pytest.mark.parametrize("saved_token", [None, "global-token"])
def test_clientside_credentials_override_global_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved_token: str | None
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_NON_INTERACTIVE", "1")
    if saved_token is not None:
        (tmp_path / "access-token").write_text(saved_token)
    config: Final = GithubCopilotConfig()
    base: Final = "https://api.individual.githubcopilot.com"
    assert config.get_openai_compatible_provider_info(
        model="test-model", api_base=base, api_key="caller-token", custom_llm_provider="github_copilot"
    ) == (base, "caller-token", "github_copilot")
    headers: Final = config.validate_environment(
        headers={}, model="test-model", messages=[], optional_params={}, litellm_params={}, api_key="caller-token"
    )
    assert headers["Authorization"] == "Bearer caller-token"
    assert headers["copilot-integration-id"] == "vscode-chat"
    embedding_headers: Final = GithubCopilotEmbeddingConfig().validate_environment(
        headers={}, model="test-model", messages=[], optional_params={}, litellm_params={}, api_key="caller-token"
    )
    assert embedding_headers["Authorization"] == "Bearer caller-token"


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_blank_credentials_fall_back_to_saved_copilot_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_key: str | None
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_NON_INTERACTIVE", "1")
    (tmp_path / "access-token").write_text("saved-token")
    config: Final = GithubCopilotConfig()
    base: Final = "https://copilot.example/v1"
    assert config.get_openai_compatible_provider_info(
        model="test-model", api_base=base, api_key=api_key, custom_llm_provider="github_copilot"
    ) == (base, "saved-token", "github_copilot")
    headers: Final = config.validate_environment(
        headers={}, model="test-model", messages=[], optional_params={}, litellm_params={}, api_key=api_key
    )
    assert headers["Authorization"] == "Bearer saved-token"
    embedding_headers: Final = GithubCopilotEmbeddingConfig().validate_environment(
        headers={}, model="test-model", messages=[], optional_params={}, litellm_params={}, api_key=api_key
    )
    assert embedding_headers["Authorization"] == "Bearer saved-token"


def test_non_interactive_provider_resolution_allows_unseeded_authenticator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_NON_INTERACTIVE", "1")
    monkeypatch.delenv("GITHUB_COPILOT_API_BASE", raising=False)
    assert GithubCopilotConfig().get_openai_compatible_provider_info(
        model="test-model", api_base=None, api_key=None, custom_llm_provider="github_copilot"
    ) == ("https://api.githubcopilot.com", None, "github_copilot")


def test_non_interactive_resolution_and_keyless_router_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_NON_INTERACTIVE", "1")
    with respx.mock(assert_all_called=False) as http:
        model, provider, api_key, _ = get_llm_provider(model="github_copilot/test-model")
        assert (model, provider, api_key) == ("test-model", "github_copilot", None)
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "keyless-model",
                    "litellm_params": {"model": "github_copilot/test-model"},
                }
            ],
            num_retries=0,
        )
    deployments: Final = router.get_model_list(model_name="keyless-model")
    assert len(deployments) == 1
    assert deployments[0]["litellm_params"]["model"] == "github_copilot/test-model"
    assert not deployments[0]["litellm_params"].get("api_key")
    assert http.calls.call_count == 0


@pytest.mark.parametrize("api_key", [None, "", "   "])
@pytest.mark.parametrize("experimental_handler", [False, True])
def test_completion_uses_saved_login_for_blank_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_key: str | None, experimental_handler: bool
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_NON_INTERACTIVE", "1")
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", str(experimental_handler).lower())
    (tmp_path / "access-token").write_text("saved-token")
    response: Final = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    with respx.mock(assert_all_called=True) as http:
        upstream: Final = http.post("https://copilot.example/v1/chat/completions").respond(json=response)
        api_base: Final = (
            "https://copilot.example/v1/chat/completions" if experimental_handler else "https://copilot.example/v1"
        )
        completion(
            model="github_copilot/test-model",
            api_key=api_key,
            api_base=api_base,
            messages=[{"role": "user", "content": "hi"}],
        )
    assert upstream.calls.last.request.headers["authorization"] == "Bearer saved-token"


def test_missing_copilot_key_never_uses_openai_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_NON_INTERACTIVE", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-openai-key")
    monkeypatch.delenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", raising=False)
    with respx.mock(assert_all_called=False) as http:
        with pytest.raises(AuthenticationError):
            completion(
                model="github_copilot/test-model",
                api_base="https://copilot.example/v1",
                messages=[{"role": "user", "content": "hi"}],
            )
    assert http.calls.call_count == 0


@pytest.mark.asyncio
async def test_clientside_credentials_stay_request_scoped_and_rotate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_NON_INTERACTIVE", "1")
    monkeypatch.delenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    response: Final = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    with respx.mock(assert_all_called=True) as http:
        shared: Final = http.post("https://shared.example/v1/chat/completions").respond(json=response)
        caller: Final = http.post("https://caller.example/v1/chat/completions").respond(json=response)
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "shared-model",
                    "litellm_params": {
                        "model": "github_copilot/test-model",
                        "api_key": "shared-token",
                        "api_base": "https://shared.example/v1",
                    },
                    "model_info": {"id": "shared-deployment", "base_model": "github_copilot/test-model"},
                }
            ],
            num_retries=0,
        )
        original: Final = router.get_model_list(model_name="shared-model")
        await router.acompletion(
            model="shared-model",
            messages=[{"role": "user", "content": "hi"}],
            api_key="caller-token",
            api_base="https://caller.example/v1",
        )
        await router.acompletion(model="shared-model", messages=[{"role": "user", "content": "hi"}])
        await router.acompletion(
            model="shared-model",
            messages=[{"role": "user", "content": "hi"}],
            api_key="rotated-token",
            api_base="https://caller.example/v1",
        )
        await router.acompletion(model="shared-model", messages=[{"role": "user", "content": "hi"}])
    assert [call.request.headers["authorization"] for call in caller.calls] == [
        "Bearer caller-token",
        "Bearer rotated-token",
    ]
    assert [call.request.headers["authorization"] for call in shared.calls] == ["Bearer shared-token"] * 2
    assert router.get_model_list(model_name="shared-model") == original
    assert len(original) == 1
    assert original[0]["model_info"]["base_model"] == "github_copilot/test-model"


def test_github_copilot_config_get_openai_compatible_provider_info():
    """Test the GitHub Copilot configuration provider info retrieval."""

    config = GithubCopilotConfig()

    # Mock the authenticator to avoid actual API calls
    mock_api_key = "gh.test-key-123456789"
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = mock_api_key
    # Test with dynamic endpoint
    config.authenticator.get_api_base.return_value = "https://api.enterprise.githubcopilot.com"

    # Test with default values
    model = "github_copilot/gpt-4"
    (
        api_base,
        dynamic_api_key,
        custom_llm_provider,
    ) = config.get_openai_compatible_provider_info(
        model=model,
        api_base=None,
        api_key=None,
        custom_llm_provider="github_copilot",
    )

    assert api_base == "https://api.enterprise.githubcopilot.com"
    assert dynamic_api_key == mock_api_key
    assert custom_llm_provider == "github_copilot"

    # Test fallback to default if no dynamic endpoint
    config.authenticator.get_api_base.return_value = None
    (
        api_base,
        dynamic_api_key,
        custom_llm_provider,
    ) = config.get_openai_compatible_provider_info(
        model=model,
        api_base=None,
        api_key=None,
        custom_llm_provider="github_copilot",
    )
    assert api_base == "https://api.githubcopilot.com"

    # Test with authentication failure
    config.authenticator.get_api_key.side_effect = GetAccessTokenError(
        message="Failed to get API key",
        status_code=401,
    )

    with pytest.raises(AuthenticationError) as excinfo:
        config.get_openai_compatible_provider_info(
            model=model,
            api_base=None,
            api_key=None,
            custom_llm_provider="github_copilot",
        )

    assert "Failed to get API key" in str(excinfo.value)


@patch("litellm.llms.github_copilot.authenticator.Authenticator.get_api_key")
@patch("litellm.main.openai_chat_completions.completion")
@patch("litellm.llms.openai.openai.OpenAIChatCompletion.completion")
def test_completion_github_copilot_mock_response(
    mock_class_completion, mock_instance_completion, mock_get_api_key, monkeypatch
):
    """Test the completion function with GitHub Copilot provider."""

    # Force chat path through the patched openai_chat_completions instance even if
    # a previous test left EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER set in the env.
    monkeypatch.delenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", raising=False)

    mock_api_key = "gh.test-key-123456789"
    mock_get_api_key.return_value = mock_api_key

    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Hello, I'm GitHub Copilot!"
    # Patch both the class method and the live module-level instance to survive
    # conftest module reloads that can swap which class object is in use.
    mock_class_completion.return_value = mock_response
    mock_instance_completion.return_value = mock_response

    messages = [
        {"role": "system", "content": "You're GitHub Copilot, an AI assistant."},
        {"role": "user", "content": "Hello, who are you?"},
    ]

    headers = {
        "editor-version": "Neovim/0.9.0",
        "Copilot-Integration-Id": "vscode-chat",
    }

    response = completion(
        model="github_copilot/gpt-4",
        messages=messages,
        extra_headers=headers,
    )

    assert response is not None

    assert mock_get_api_key.call_count >= 1

    # Exactly one of the two patched targets should have been used.
    invoked = [m for m in (mock_class_completion, mock_instance_completion) if m.called]
    assert len(invoked) == 1
    invoked[0].assert_called_once()
    _, kwargs = invoked[0].call_args

    assert "headers" in kwargs
    assert kwargs.get("model") == "gpt-4"
    assert kwargs.get("messages") == messages


def test_transform_messages_disable_copilot_system_to_assistant(monkeypatch):
    """Test that system messages are converted to assistant unless disable_copilot_system_to_assistant is True."""
    from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig

    # Save original value
    original_flag = litellm.disable_copilot_system_to_assistant
    try:
        # Case 1: Flag is False (default, conversion happens)
        litellm.disable_copilot_system_to_assistant = False
        config = GithubCopilotConfig()
        messages = [
            {"role": "system", "content": "System message."},
            {"role": "user", "content": "User message."},
        ]
        out = config.transform_messages([m.copy() for m in messages], model="github_copilot/gpt-4")
        assert out[0]["role"] == "assistant"
        assert out[1]["role"] == "user"

        # Case 2: Flag is True (conversion does not happen)
        litellm.disable_copilot_system_to_assistant = True
        out = config.transform_messages([m.copy() for m in messages], model="github_copilot/gpt-4")
        assert out[0]["role"] == "system"
        assert out[1]["role"] == "user"

        # Case 3: Flag is False again (conversion happens)
        litellm.disable_copilot_system_to_assistant = False
        out = config.transform_messages([m.copy() for m in messages], model="github_copilot/gpt-4")
        assert out[0]["role"] == "assistant"
        assert out[1]["role"] == "user"
    finally:
        # Restore original value
        litellm.disable_copilot_system_to_assistant = original_flag


def test_x_initiator_header_user_request():
    """Test that user-only messages result in X-Initiator: user header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "Hello!"},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "user"


def test_x_initiator_header_agent_request_with_assistant():
    """Test that messages with assistant role result in X-Initiator: agent header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "assistant", "content": "I can help you."},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "agent"


def test_x_initiator_header_agent_request_with_tool():
    """Test that messages with tool role result in X-Initiator: agent header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "tool", "content": "Tool response.", "tool_call_id": "123"},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "agent"


def test_x_initiator_header_mixed_messages_with_agent_roles():
    """Test that mixed messages with agent roles (assistant/tool) result in X-Initiator: agent header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Previous response."},
        {"role": "user", "content": "Follow up question."},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "agent"


def test_x_initiator_header_user_only_messages():
    """Test that user + system only messages result in X-Initiator: user header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "Hello"},
        {"role": "user", "content": "Follow up question."},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "user"


def test_x_initiator_header_empty_messages():
    """Test that empty messages result in X-Initiator: user header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = []

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "user"


def test_x_initiator_header_system_only_messages():
    """Test that system-only messages result in X-Initiator: user header"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "system", "content": "You are an assistant."},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["X-Initiator"] == "user"


def test_copilot_vision_request_header_with_image():
    """Test that Copilot-Vision-Request header is added when messages contain images"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,abc123"},
                },
            ],
        }
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4-vision-preview",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["Copilot-Vision-Request"] == "true"
    assert headers["X-Initiator"] == "user"


def test_copilot_vision_request_header_text_only():
    """Test that Copilot-Vision-Request header is not added for text-only messages"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {"role": "user", "content": "Just a text message"},
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert "Copilot-Vision-Request" not in headers
    assert headers["X-Initiator"] == "user"


def test_copilot_vision_request_header_with_type_image_url():
    """Test that Copilot-Vision-Request header is added for content with type: image_url"""
    config = GithubCopilotConfig()

    # Mock the authenticator
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.return_value = "gh.test-key-123"
    config.authenticator.get_api_base.return_value = None

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze this image"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image.jpg"},
                },
            ],
        }
    ]

    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4-vision-preview",
        messages=messages,
        optional_params={},
        litellm_params={},
        api_key=None,
        api_base=None,
    )

    assert headers["Copilot-Vision-Request"] == "true"
    assert headers["X-Initiator"] == "user"


class TestGithubCopilotTransformResponse:
    """
    Tests for GithubCopilotConfig.transform_response handling of Anthropic-native
    responses from newer Copilot models (e.g. claude-opus-4.7, claude-opus-4.8).

    See: https://github.com/BerriAI/litellm/issues/29391
    """

    def _make_mock_response(self, json_data: dict, status_code: int = 200):
        """Create a mock httpx.Response with the given JSON body."""
        response = httpx.Response(
            status_code=status_code,
            json=json_data,
            headers={"content-type": "application/json"},
        )
        return response

    def _make_logging_obj(self):
        """Create a mock logging object."""
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        return logging_obj

    def test_transform_response_with_standard_choices(self):
        """Standard OpenAI-format response with choices should work normally."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "github_copilot/claude-opus-4.8",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.8",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].message.content == "Hello!"
        assert result.choices[0].finish_reason == "stop"

    def test_transform_response_no_choices_anthropic_native(self):
        """
        Newer Copilot models (opus-4.7, 4.8) may return Anthropic-native format
        without choices. This must not crash with IndexError.
        """
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_01ABC",
            "type": "message",
            "role": "assistant",
            "model": "github_copilot/claude-opus-4.7",
            "content": [{"type": "text", "text": "H"}],
            "stop_reason": "max_tokens",
            "usage": {
                "input_tokens": 14,
                "output_tokens": 1,
                "total_tokens": 15,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.7",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].message.content == "H"
        assert result.choices[0].finish_reason == "length"

    def test_transform_response_empty_choices(self):
        """Response with choices=[] should not crash."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_01ABC",
            "model": "github_copilot/claude-opus-4.7",
            "choices": [],
            "usage": {
                "input_tokens": 14,
                "output_tokens": 1,
                "total_tokens": 15,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.7",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.choices) >= 1
        assert result.choices[0].finish_reason == "length"

    def test_transform_response_no_choices_no_content(self):
        """
        Response with neither choices nor content (usage-only) should not crash.
        This is the exact case triggered by max_tokens=1 on newer models.
        """
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_01ABC",
            "model": "github_copilot/claude-opus-4.8",
            "usage": {
                "input_tokens": 14,
                "output_tokens": 1,
                "total_tokens": 15,
            },
            "copilot_usage": {
                "token_details": [],
                "total_nano_aiu": 9500000,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.8",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert len(result.choices) >= 1
        assert result.choices[0].message.content == ""
        assert result.choices[0].finish_reason == "length"

    def test_transform_response_anthropic_native_tool_use(self):
        """tool_use blocks must be converted to OpenAI tool_calls on the message."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_tool",
            "type": "message",
            "role": "assistant",
            "model": "github_copilot/claude-opus-4.8",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_01ABC",
                    "name": "get_weather",
                    "input": {"location": "Boston, MA"},
                }
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 20,
                "total_tokens": 30,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.8",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "What's the weather?"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].finish_reason == "tool_calls"
        assert result.choices[0].message.tool_calls is not None
        assert len(result.choices[0].message.tool_calls) == 1
        assert result.choices[0].message.tool_calls[0]["id"] == "toolu_01ABC"
        assert result.choices[0].message.tool_calls[0]["function"]["name"] == "get_weather"
        assert '"Boston, MA"' in result.choices[0].message.tool_calls[0]["function"]["arguments"]

    def test_transform_response_anthropic_native_multiple_text_blocks(self):
        """All text blocks must be concatenated, not only the first."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_multi_text",
            "type": "message",
            "role": "assistant",
            "model": "github_copilot/claude-opus-4.7",
            "content": [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world!"},
            ],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 5,
                "output_tokens": 3,
                "total_tokens": 8,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.7",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].message.content == "Hello world!"
        assert result.choices[0].finish_reason == "stop"

    def test_transform_response_anthropic_native_thinking_then_text(self):
        """Thinking blocks are preserved; following text is still extracted."""
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        response_json = {
            "id": "msg_vrtx_thinking",
            "type": "message",
            "role": "assistant",
            "model": "github_copilot/claude-opus-4.8",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Let me reason about this.",
                    "signature": "sig123",
                },
                {"type": "text", "text": "The answer is 42."},
            ],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
            },
        }

        raw_response = self._make_mock_response(response_json)
        model_response = ModelResponse()

        result = config.transform_response(
            model="github_copilot/claude-opus-4.8",
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=self._make_logging_obj(),
            request_data={},
            messages=[{"role": "user", "content": "What is the answer?"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        assert result.choices[0].message.content == "The answer is 42."
        assert result.choices[0].message.thinking_blocks is not None
        assert len(result.choices[0].message.thinking_blocks) == 1
        assert result.choices[0].finish_reason == "stop"

    def test_transform_response_invalid_json_falls_through_to_super(self):
        """
        When raw_response.json() raises an exception (e.g. non-JSON body),
        transform_response should delegate to super() without crashing.
        """
        config = GithubCopilotConfig()
        config.authenticator = MagicMock()

        raw_response = httpx.Response(
            status_code=200,
            content=b"not valid json at all",
            headers={"content-type": "text/plain"},
        )
        model_response = ModelResponse()

        with pytest.raises(json.JSONDecodeError):
            config.transform_response(
                model="github_copilot/claude-opus-4.7",
                raw_response=raw_response,
                model_response=model_response,
                logging_obj=self._make_logging_obj(),
                request_data={},
                messages=[{"role": "user", "content": "Hi"}],
                optional_params={},
                litellm_params={},
                encoding=None,
            )


class TestGithubCopilotTransformParsedResponseDict:
    """
    Tests for GithubCopilotConfig.transform_parsed_response_dict, the hook the
    OpenAI SDK handler calls on its parsed response. That handler bypasses
    transform_response, so this is the seam that repairs empty-choices responses
    from newer Copilot Claude models on the live completion path.

    See: https://github.com/BerriAI/litellm/issues/30927
    """

    def test_synthesizes_choices_from_anthropic_content(self):
        config = GithubCopilotConfig()

        parsed = {
            "id": "msg_vrtx_01",
            "model": "claude-opus-4.8",
            "object": "chat.completion",
            "choices": [],
            "content": [{"type": "text", "text": "Hello!"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }

        repaired = config.transform_parsed_response_dict(parsed)

        assert len(repaired["choices"]) == 1
        choice = repaired["choices"][0]
        assert choice["message"]["content"] == "Hello!"
        assert choice["finish_reason"] == "stop"
        assert repaired["usage"]["prompt_tokens"] == 10
        assert repaired["usage"]["completion_tokens"] == 5
        assert repaired["usage"]["total_tokens"] == 15

    def test_passthrough_when_choices_present(self):
        config = GithubCopilotConfig()

        parsed = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        }

        assert config.transform_parsed_response_dict(parsed) is parsed


@patch("litellm.llms.openai.openai.OpenAIChatCompletion._get_openai_client")
@patch("litellm.llms.openai.openai.OpenAIChatCompletion.make_sync_openai_chat_completion_request")
def test_openai_handler_repairs_github_copilot_empty_choices(mock_request, mock_get_client):
    """
    The OpenAI SDK handler calls convert_to_model_response_object directly on the
    SDK's parsed output, bypassing transform_response. convert raises APIError on
    empty choices, so the handler must route github_copilot responses through
    transform_parsed_response_dict first. Removing that wiring (or resolving a
    config without the override) fails this test with APIError.

    See: https://github.com/BerriAI/litellm/issues/30927
    """
    from litellm.llms.openai.openai import OpenAIChatCompletion

    mock_get_client.return_value = MagicMock()

    class _FakeSDKResponse:
        def model_dump(self):
            return {
                "id": "msg_vrtx_01",
                "model": "claude-opus-4.8",
                "object": "chat.completion",
                "choices": [],
                "content": [{"type": "text", "text": "Hi there"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 3},
            }

    mock_request.return_value = ({}, _FakeSDKResponse())

    result = OpenAIChatCompletion().completion(
        model="claude-opus-4.8",
        messages=[{"role": "user", "content": "Hi"}],
        model_response=ModelResponse(),
        timeout=60.0,
        optional_params={},
        litellm_params={},
        logging_obj=MagicMock(),
        custom_llm_provider="github_copilot",
        client=MagicMock(),
        api_key="gh.test-key-123456789",
        acompletion=False,
    )

    assert isinstance(result, ModelResponse)
    assert result.choices[0].message.content == "Hi there"
    assert result.choices[0].finish_reason == "stop"
    mock_request.assert_called_once()


def test_validate_environment_uses_per_user_session_and_skips_authenticator():
    from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

    config = GithubCopilotConfig()
    config.authenticator = MagicMock()
    config.authenticator.get_api_key.side_effect = AssertionError("shared authenticator must not run")

    session = GithubCopilotUserSession(token="user-copilot-token", api_base="https://api.githubcopilot.com")
    headers = config.validate_environment(
        headers={},
        model="github_copilot/gpt-4o",
        messages=[],
        optional_params={},
        litellm_params={"github_copilot_user_session": session},
    )
    assert headers["Authorization"] == "Bearer user-copilot-token"
    config.authenticator.get_api_key.assert_not_called()


def test_transform_response_carries_upstream_usage():
    """Usage from the upstream Copilot payload must survive so TPM limits and spend work."""
    config = GithubCopilotConfig()
    raw_response = httpx.Response(
        200,
        json={
            "id": "chatcmpl-u",
            "object": "chat.completion",
            "created": 1,
            "model": "github_copilot/gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        },
    )
    result = config.transform_response(
        model="github_copilot/gpt-4o",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(model_call_details={}),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 7
    assert result.usage.total_tokens == 18


def _config_signed_in_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client_id: str | None
) -> GithubCopilotConfig:
    (tmp_path / "access-token").write_text("ghu_test-token")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    if client_id is None:
        monkeypatch.delenv("GITHUB_COPILOT_CLIENT_ID", raising=False)
    else:
        monkeypatch.setenv("GITHUB_COPILOT_CLIENT_ID", client_id)
    return GithubCopilotConfig()


@pytest.mark.parametrize(
    ("client_id", "integration_id"),
    [
        (None, "vscode-chat"),
        ("Iv1.b507a08c87ecfe98", "vscode-chat"),
        ("Iv23liCustomApp", "copilot-developer-cli"),
    ],
    ids=["default_app", "default_app_set_explicitly", "custom_github_app"],
)
def test_shared_login_tells_copilot_the_integration_its_github_app_is_allowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client_id: str | None, integration_id: str
) -> None:
    config: Final = _config_signed_in_through(monkeypatch, tmp_path, client_id)

    headers: Final = config.validate_environment(
        headers={},
        model="github_copilot/claude-opus-4.5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
    )

    assert headers["copilot-integration-id"] == integration_id, headers


def test_caller_integration_id_header_still_wins_for_a_custom_github_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config: Final = _config_signed_in_through(monkeypatch, tmp_path, "Iv23liCustomApp")

    headers: Final = config.validate_environment(
        headers={"copilot-integration-id": "vscode-chat"},
        model="github_copilot/gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
    )

    assert headers["copilot-integration-id"] == "vscode-chat", headers
