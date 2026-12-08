"""Tests for download_pdfs.sh. They download from file:// URLs, so they need no network."""
import hashlib
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / 'download_pdfs.sh'


def run_script(document_list: Path, folder: Path) -> subprocess.CompletedProcess:
    return subprocess.run([str(SCRIPT), str(document_list), str(folder)], capture_output=True, text=True)


def make_source(tmp_path: Path) -> Path:
    source = tmp_path / 'source' / 'KIID_Example.pdf'
    source.parent.mkdir()
    source.write_bytes(b'%PDF-1.4 example')
    return source


def test_a_file_that_matches_its_hash_is_downloaded(tmp_path):
    source = make_source(tmp_path)
    document_list = tmp_path / 'documents.txt'
    document_list.write_text(f'{hashlib.sha256(source.read_bytes()).hexdigest()}  {source.as_uri()}\n')

    result = run_script(document_list, tmp_path / 'pdfs')

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'pdfs' / 'KIID_Example.pdf').read_bytes() == source.read_bytes()


def test_a_file_that_does_not_match_its_hash_stops_the_script(tmp_path):
    source = make_source(tmp_path)
    document_list = tmp_path / 'documents.txt'
    document_list.write_text(f'{"0" * 64}  {source.as_uri()}\n')

    result = run_script(document_list, tmp_path / 'pdfs')

    assert result.returncode != 0
    assert 'KIID_Example.pdf' in result.stderr
