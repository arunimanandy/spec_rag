from typing import Callable
import uuid
from utils import Document, getTokenCount, deterministic_id, RequestedChunkingType
from MetadataAwareChunker import getSectionedChunks,addExtraDocumentWideMetadataForReason, getFullSectionChunks, getCRChunks, getTableAwareChunks, build_contextual_prefix
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from settings import config
import os 
import time
from CollectionNames import SPECS_AND_DISCUSSIONS as SPEC_COLL_NAME, DIFFS as DIFF_COLL_NAME, REASONING_DOCS as TDOC_COLL_NAME

class DBClient:
    def getDocsFromFilePath(self,file_list:list[str],metadata_func:Callable[[str,str],dict]=addExtraDocumentWideMetadataForReason,doc_dir:str=config["DOC_DIR"],requested_chunking_type: RequestedChunkingType=RequestedChunkingType.SECTION)->list[Document]:
        """@file_list: list(str) of file names. Not absolute/relative paths
        @metadata_func: function that will be used to extract the document wide metadata
        @doc_dir: directory where the documents are located
        """
        docs = []
        file_list = [os.path.join(doc_dir,file) for file in file_list]
        match requested_chunking_type:
            case RequestedChunkingType.FULL_SECTION:
                docs = getFullSectionChunks(file_list,addExtraDocumentWideMetadata=metadata_func)
            case RequestedChunkingType.SECTION:
                docs = getSectionedChunks(file_list,addExtraDocumentWideMetadata=metadata_func)
            case RequestedChunkingType.TABLE_AWARE:
                docs = getTableAwareChunks(file_list,addExtraDocumentWideMetadata=metadata_func)
            case RequestedChunkingType.CR:
                docs = getCRChunks(file_list)
            case _:
                raise ValueError(f"Unknown requested_chunking_type: {requested_chunking_type}")
        return docs

    def _add_doc_list_to_db(self,docs:list[Document]):
        """Adds the given list of documents to the collection"""
        if len(docs) ==0:
            print("No documents to add to DB")
            return
        document_texts = []
        uuids = []
        metadatas = []
        for doc in docs:
            if not doc.page_content or not doc.metadata or doc.page_content.strip() == "" or doc.metadata =={}:
                print(f"Skipping doc with empty content or metadata: {doc}")
                continue
            uuids.append(deterministic_id(doc.page_content, doc.metadata))
            # Prepend contextual prefix for richer embeddings
            prefix = build_contextual_prefix(doc.metadata)
            document_texts.append(prefix + doc.page_content)
            metadatas.append(doc.metadata)

        if len(document_texts) != len(metadatas)  or len(uuids) != len(metadatas) or len(uuids) != len(document_texts):
            raise ValueError("DBClient: documents and metadatas length mismatch before add")

        try:
            self.collection.add(documents=document_texts,metadatas=metadatas,ids=uuids)
        except Exception as e:
            print(f"Error adding documents to DB: {e}")
            uuids = [str(uuid.uuid4()) for _ in range(len(document_texts))]
            self.collection.add(documents=document_texts,metadatas=metadatas,ids=uuids)

    def _filter_oversized_docs(self, docs: list[Document]) -> list[Document]:
        """Remove docs that exceed the embedding model's max token limit.
        For local models, uses a fast word-count approximation (1 word ~ 1.3 tokens).
        For OpenAI models, uses tiktoken for exact count."""
        is_local_model = "/" in self.embedding_model_name
        # BAAI/bge-m3: 8192 tokens max; OpenAI: 8191
        max_tokens = 8192 if is_local_model else 8191
        # Word-to-token ratio ~1.3 for English; use conservative threshold
        max_words = int(max_tokens / 1.3) if is_local_model else None

        filtered = []
        skipped = 0
        for doc in docs:
            if is_local_model:
                word_count = len(doc.page_content.split())
                if word_count > max_words:
                    skipped += 1
                    continue
            else:
                token_count = getTokenCount(doc.page_content, model_name=self.embedding_model_name)
                if token_count > max_tokens:
                    skipped += 1
                    continue
            filtered.append(doc)

        if skipped:
            print(f"  Filtered out {skipped} oversized docs (>{max_tokens} tokens)")
        return filtered

    def _safe_add_docs(self,docs:list[Document],batch_num:int|str,attempt:int=1,max_attempts:int=3):
        if not docs or len(docs) == 0:
            print(f"Batch {batch_num} is empty — skipping.")
            return

        try:
            self._add_doc_list_to_db(docs)
            print(f"just added batch {batch_num}")
        except Exception as e:
            if attempt < max_attempts:
                wait = attempt * 5
                print(f"Error on batch {batch_num}, attempt {attempt} {e}. Retrying in {wait}s...")
                time.sleep(wait)
                self._safe_add_docs(docs,batch_num=batch_num,attempt=attempt+1,max_attempts=max_attempts)
            else:
                print(f"Failed batch {batch_num} after {max_attempts} attempts.")
                raise e

    def add_docs_to_db(self,docs:list[Document]):
        # Filter out oversized docs before batching
        docs = self._filter_oversized_docs(docs)
        batch_size = 5000  # larger batches — ChromaDB handles embedding internally
        i=1
        while (i-1) * batch_size < len(docs):
            print(f" ****** \n\n number of chunks is {len(docs)} and we are on batch {i}. \n\n")
            self._safe_add_docs(docs[(i-1)*batch_size:i*batch_size],batch_num=i,max_attempts=3)
            i+=1
        print(f"added {len(docs)} documents to the database")

    def _get_embedding_model_function(self,embedding_model_name:str):
        """Returns the embedding function for the given model name.
        Supports OpenAI models and any HuggingFace SentenceTransformer model (identified by a '/' in the name)."""
        if "/" in embedding_model_name:
            from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
            return SentenceTransformerEmbeddingFunction(model_name=embedding_model_name)
        return OpenAIEmbeddingFunction(model_name=embedding_model_name,api_key=config["API_KEY"])
    
    def __init__(self,embedding_model_name:str="BAAI/bge-m3",collection_name:str=SPEC_COLL_NAME,db_dir_path:str=config["CHROMA_DIR"]):
        #construct chroma base db     
        self.chroma_client = chromadb.PersistentClient(path=db_dir_path)
        self.embedding_model_name = embedding_model_name
        embeddings = self._get_embedding_model_function(embedding_model_name)
        self.collection = self.chroma_client.get_or_create_collection(name=collection_name, embedding_function=embeddings)

    def updateDBFromFileList(self,new_file_list:list[str],metadata_func:Callable[[str,str],dict]=addExtraDocumentWideMetadataForReason,doc_dir:str=config["DOC_DIR"],requested_chunking_type: RequestedChunkingType=RequestedChunkingType.SECTION):
        """@new_file_list: list(str) list of file names (not abs paths)
        Turn the new files in DOC_DIR into a list of documents and add them
        to the vector store."""
        new_docs = self.getDocsFromFilePath(new_file_list,metadata_func=metadata_func,doc_dir=doc_dir,requested_chunking_type=requested_chunking_type)
        self.add_docs_to_db(new_docs)

    def delFromDB(self,filter):
        """Delete all documents from the DB that match the given filter.
        @filter: metadata filter to apply to the deletion. Follow chroma syntax for filtering at https://docs.trychroma.com/docs/querying-collections/metadata-filtering"""
        self.collection.delete(where=filter)

    def queryDB(self,query_text:str,k:int,filter:dict={})->list[Document]:
        """k is how many docs to retrieve, query_text is what we query with.
        @filter: metadata filter to apply to the query. Follow chroma syntax for filtering at https://docs.trychroma.com/docs/querying-collections/metadata-filtering"""
        if filter == {}:
            db_resp = self.collection.query(query_texts=[query_text],n_results=k)
        else:
            db_resp = self.collection.query(query_texts=[query_text],n_results=k,where=filter)

        docs = []
        for doc,meta in zip(db_resp['documents'][0],db_resp['metadatas'][0]):
            docs.append(Document(page_content=doc,metadata=meta))
        return docs

    def queryDBWithScores(self,query_text:str,k:int,filter:dict={}) -> dict:
        """Queries the DB with the given list of query_texts and returns the results along with their scores.
        @filter: metadata filter to apply to the query. Follow chroma syntax for filtering at https://docs.trychroma.com/docs/querying-collections/metadata-filtering"""
        if filter == {}:
            db_resp = self.collection.query(query_texts=[query_text],n_results=k,include=["documents", "metadatas", "distances"])
        else:
            db_resp = self.collection.query(query_texts=[query_text],n_results=k,where=filter,include=["documents", "metadatas", "distances"])
        return db_resp
    
    def getAllDocsFromDB(self)->list[Document]:
        """Returns all documents in the DB as a list of Document objects."""
        db_resp = self.collection.get(include=["documents", "metadatas"])
        docs = []

        for doc,meta in zip(db_resp['documents'],db_resp['metadatas']):
            docs.append(Document(page_content=doc,metadata=meta))
        return docs

    
    
if __name__ == "__main__":
    file_list = ["38214-hc0.docx"]
    print(DBClient.addDocsFromFilePath(file_list))