from DBClient import DBClient
import os
from utils import convertAllDocToDocx, getAllFilesInDirMatchingFormat, RequestedChunkingType
from MetadataAwareChunker import addExtraDocumentWideMetadataForContext
from CollectionNames import SPECS_AND_DISCUSSIONS

COLLECTION_NAME = SPECS_AND_DISCUSSIONS
DB_DIR_PATH = os.path.join("baseline", "db")
DOC_DIR_PATH = "data"


def get_all_docx_files_recursive(root_dir: str) -> list[tuple[str, str]]:
    """Returns list of (dir_path, filename) for all .docx files under root_dir."""
    results = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith('.docx'):
                results.append((dirpath, f))
    return results


def parse_spec_list(file_list, db: DBClient, doc_dir: str):
    db.updateDBFromFileList(
        file_list,
        metadata_func=addExtraDocumentWideMetadataForContext,
        doc_dir=doc_dir,
        requested_chunking_type=RequestedChunkingType.TABLE_AWARE
    )


if __name__ == "__main__":
    db = DBClient(embedding_model_name="BAAI/bge-m3", collection_name=COLLECTION_NAME, db_dir_path=DB_DIR_PATH)

    # Recursively walk data/ subdirectories (ngap/, xnap/, f1ap/, etc.)
    for dirpath, filename in get_all_docx_files_recursive(DOC_DIR_PATH):
        print(f"Processing: {os.path.join(dirpath, filename)}")
        parse_spec_list([filename], db, doc_dir=dirpath)

    print(db.queryDB("What is 5G?", k=3))
