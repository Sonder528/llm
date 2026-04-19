from click.testing import CliRunner
import os
import sys
from unittest.mock import ANY
import llm
from llm import cli
import pytest

TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\xa6\x00\x00\x01\x1a"
    b"\x02\x03\x00\x00\x00\xe6\x99\xc4^\x00\x00\x00\tPLTE\xff\xff\xff"
    b"\x00\xff\x00\xfe\x01\x00\x12t\x01J\x00\x00\x00GIDATx\xda\xed\xd81\x11"
    b"\x000\x08\xc0\xc0.]\xea\xaf&Q\x89\x04V\xe0>\xf3+\xc8\x91Z\xf4\xa2\x08EQ\x14E"
    b"Q\x14EQ\x14EQ\xd4B\x91$I3\xbb\xbf\x08EQ\x14EQ\x14EQ\x14E\xd1\xa5"
    b"\xd4\x17\x91\xc6\x95\x05\x15\x0f\x9f\xc5\t\x9f\xa4\x00\x00\x00\x00IEND\xaeB`"
    b"\x82"
)

TINY_WAV = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00D\xac\x00\x00"


@pytest.mark.parametrize(
    "attachment_type,attachment_content",
    [
        ("image/png", TINY_PNG),
        ("audio/wav", TINY_WAV),
    ],
)
def test_prompt_attachment(mock_model, logs_db, attachment_type, attachment_content):
    runner = CliRunner()
    mock_model.enqueue(["two boxes"])
    result = runner.invoke(
        cli.cli,
        ["prompt", "-m", "mock", "describe file", "-a", "-"],
        input=attachment_content,
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert "two boxes\n" in result.output
    assert mock_model.history[0][0].attachments[0] == llm.Attachment(
        type=attachment_type, path=None, url=None, content=attachment_content, _id=ANY
    )

    # Check it was logged correctly
    conversations = list(logs_db["conversations"].rows)
    assert len(conversations) == 1
    conversation = conversations[0]
    assert conversation["model"] == "mock"
    assert conversation["name"] == "describe file"
    response = list(logs_db["responses"].rows)[0]
    attachment = list(logs_db["attachments"].rows)[0]
    assert attachment == {
        "id": ANY,
        "type": attachment_type,
        "path": None,
        "url": None,
        "content": attachment_content,
    }
    prompt_attachment = list(logs_db["prompt_attachments"].rows)[0]
    assert prompt_attachment["attachment_id"] == attachment["id"]
    assert prompt_attachment["response_id"] == response["id"]


def _count_open_fds():
    """Count open file descriptors (macOS and Linux only)."""
    if sys.platform == "darwin":
        fd_dir = "/dev/fd"
    elif sys.platform == "linux":
        fd_dir = "/proc/self/fd"
    else:
        return None
    return len(os.listdir(fd_dir))


@pytest.mark.skipif(
    sys.platform not in ("darwin", "linux"),
    reason="File descriptor counting only supported on macOS and Linux",
)
def test_attachment_no_file_descriptor_leak(tmp_path):
    """Verify reading attachments from paths doesn't leak file descriptors."""
    test_file = tmp_path / "test.bin"
    test_file.write_bytes(b"x" * 1000)

    # Warm up - first call may open other resources
    attachment = llm.Attachment(path=str(test_file))
    _ = attachment.id()
    _ = attachment.content_bytes()

    baseline = _count_open_fds()

    # Create many attachments and read them
    for _ in range(100):
        a = llm.Attachment(path=str(test_file))
        _ = a.id()
        _ = a.content_bytes()

    # File descriptor count should not have grown significantly
    assert _count_open_fds() <= baseline + 5


def test_duplicate_attachments_are_deduplicated(mock_model, tmp_path):
    """Test that duplicate attachments are deduplicated and user is informed."""
    runner = CliRunner()
    mock_model.enqueue(["two boxes"])
    
    # Create a test PNG file
    test_file = tmp_path / "test.png"
    test_file.write_bytes(TINY_PNG)
    
    # Run with the same file specified multiple times
    result = runner.invoke(
        cli.cli,
        [
            "prompt",
            "-m",
            "mock",
            "describe file",
            "-a",
            str(test_file),
            "-a",
            str(test_file),
            "-a",
            str(test_file),
        ],
        catch_exceptions=False,
    )
    
    assert result.exit_code == 0, result.output
    assert "two boxes\n" in result.output
    
    # Check that only one attachment was actually used
    assert len(mock_model.history[0][0].attachments) == 1
    
    # Check that user was informed about duplicates
    assert "Warning: 2 duplicate attachment(s) will be skipped:" in result.output
    assert "Using 1 attachment(s):" in result.output
    assert str(test_file.resolve()) in result.output


def test_duplicate_attachments_with_different_paths(mock_model, tmp_path):
    """Test that attachments with different paths are treated as different."""
    runner = CliRunner()
    mock_model.enqueue(["two boxes"])
    
    # Create two different files with different content
    test_file1 = tmp_path / "test1.png"
    test_file1.write_bytes(TINY_PNG)
    test_file2 = tmp_path / "test2.wav"
    test_file2.write_bytes(TINY_WAV)
    
    # Run with both files
    result = runner.invoke(
        cli.cli,
        [
            "prompt",
            "-m",
            "mock",
            "describe file",
            "-a",
            str(test_file1),
            "-a",
            str(test_file2),
        ],
        catch_exceptions=False,
    )
    
    assert result.exit_code == 0, result.output
    assert "two boxes\n" in result.output
    
    # Check that both attachments were used (different paths)
    assert len(mock_model.history[0][0].attachments) == 2
    
    # Check that user was informed about using both attachments
    assert "Warning:" not in result.output  # No duplicates
    assert "Using 2 attachment(s):" in result.output
    assert str(test_file1.resolve()) in result.output
    assert str(test_file2.resolve()) in result.output


def test_invalid_attachment_path_reported_early():
    """Test that invalid attachment paths are reported early with clear error."""
    runner = CliRunner()
    
    # Run with a non-existent file
    result = runner.invoke(
        cli.cli,
        [
            "prompt",
            "-m",
            "mock",
            "describe file",
            "-a",
            "/nonexistent/path/to/file.png",
        ],
    )
    
    # Check that error is reported
    assert result.exit_code != 0
    assert "File /nonexistent/path/to/file.png does not exist" in result.output


def test_invalid_attachment_path_with_at_option_reported_early():
    """Test that invalid attachment paths with --at option are reported early."""
    runner = CliRunner()
    
    # Run with a non-existent file using --at option
    result = runner.invoke(
        cli.cli,
        [
            "prompt",
            "-m",
            "mock",
            "describe file",
            "--at",
            "/nonexistent/path/to/file.png",
            "image/png",
        ],
    )
    
    # Check that error is reported
    assert result.exit_code != 0
    assert "File /nonexistent/path/to/file.png does not exist" in result.output


def test_mixed_valid_and_invalid_attachments():
    """Test that when mixing valid and invalid attachments, error is reported early."""
    runner = CliRunner()
    
    # Create a valid file
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(TINY_PNG)
        valid_file = f.name
    
    try:
        # Run with one valid and one invalid file
        result = runner.invoke(
            cli.cli,
            [
                "prompt",
                "-m",
                "mock",
                "describe file",
                "-a",
                valid_file,
                "-a",
                "/nonexistent/path/to/file.png",
            ],
        )
        
        # Check that error is reported (invalid file is checked first)
        assert result.exit_code != 0
        assert "File /nonexistent/path/to/file.png does not exist" in result.output
    finally:
        import os
        os.unlink(valid_file)


def test_attachments_with_attachment_type(mock_model, tmp_path):
    """Test that attachments with --at option work correctly with deduplication."""
    runner = CliRunner()
    mock_model.enqueue(["two boxes"])
    
    # Create a test file
    test_file = tmp_path / "test.png"
    test_file.write_bytes(TINY_PNG)
    
    # Run with same file using both -a and --at options
    result = runner.invoke(
        cli.cli,
        [
            "prompt",
            "-m",
            "mock",
            "describe file",
            "-a",
            str(test_file),
            "--at",
            str(test_file),
            "image/png",
        ],
        catch_exceptions=False,
    )
    
    assert result.exit_code == 0, result.output
    assert "two boxes\n" in result.output
    
    # Check that only one attachment was actually used (same path)
    assert len(mock_model.history[0][0].attachments) == 1
    
    # Check that user was informed about duplicates
    assert "Warning: 1 duplicate attachment(s) will be skipped:" in result.output
    assert "Using 1 attachment(s):" in result.output
