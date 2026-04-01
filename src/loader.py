import base64
import logging
from pathlib import Path
from typing import Optional

import fitz
import pandas as pd
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from src.config import Config
from src.prompts import IMAGE_DESCRIPTION_PROMPT

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Loads and parses all supported file types from the dataset directory."""

    def __init__(self, config: Config):
        self.config = config
        self.dataset_dir = config.DATASET_DIR
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

    def discover_files(self) -> dict[str, list[Path]]:
        """Recursively scan the dataset directory and categorize files by type."""
        categorized: dict[str, list[Path]] = {k: [] for k in self.config.SUPPORTED_EXTENSIONS}

        for file_path in sorted(self.dataset_dir.rglob("*")):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            for category, extensions in self.config.SUPPORTED_EXTENSIONS.items():
                if ext in extensions:
                    categorized[category].append(file_path)
                    break

        return categorized

    def load_all(self, llm=None) -> list[Document]:
        """Load all documents from the dataset directory.

        Args:
            llm: Optional LLM instance for image description (must support vision).
        """
        file_map = self.discover_files()
        documents: list[Document] = []

        for pdf_path in file_map["pdf"]:
            try:
                docs = self._load_pdf(pdf_path)
                documents.extend(docs)
                logger.info("Loaded PDF: %s (%d sections)", pdf_path.name, len(docs))
            except Exception as e:
                logger.warning("Failed to load PDF %s: %s", pdf_path.name, e)

        for docx_path in file_map["word"]:
            try:
                docs = self._load_docx(docx_path)
                documents.extend(docs)
                logger.info("Loaded Word: %s (%d sections)", docx_path.name, len(docs))
            except Exception as e:
                logger.warning("Failed to load Word doc %s: %s", docx_path.name, e)

        if self.config.PROCESS_IMAGES and llm:
            for img_path in file_map["image"]:
                try:
                    doc = self._load_image(img_path, llm)
                    documents.append(doc)
                    logger.info("Loaded image: %s", img_path.name)
                except Exception as e:
                    logger.warning("Failed to load image %s: %s", img_path.name, e)

        return documents

    def load_structured_data(self) -> dict[str, pd.DataFrame]:
        """Load all CSV and Excel files into named DataFrames."""
        file_map = self.discover_files()
        dataframes: dict[str, pd.DataFrame] = {}

        for csv_path in file_map["csv"]:
            try:
                df_name = csv_path.stem
                dataframes[df_name] = pd.read_csv(csv_path)
                logger.info(
                    "Loaded CSV: %s → '%s' (%d rows, %d cols)",
                    csv_path.name, df_name,
                    dataframes[df_name].shape[0], dataframes[df_name].shape[1],
                )
            except Exception as e:
                logger.warning("Failed to load CSV %s: %s", csv_path.name, e)

        for xlsx_path in file_map["excel"]:
            try:
                xls = pd.ExcelFile(xlsx_path)
                for sheet_name in xls.sheet_names:
                    df_name = f"{xlsx_path.stem}__{sheet_name}"
                    dataframes[df_name] = pd.read_excel(xls, sheet_name=sheet_name)
                    logger.info(
                        "Loaded Excel sheet: %s[%s] → '%s' (%d rows, %d cols)",
                        xlsx_path.name, sheet_name, df_name,
                        dataframes[df_name].shape[0], dataframes[df_name].shape[1],
                    )
            except Exception as e:
                logger.warning("Failed to load Excel %s: %s", xlsx_path.name, e)

        return dataframes

    # ── Private loaders ──────────────────────────────────────────

    def _source_label(self, path: Path) -> str:
        """Build a source label preserving the subdirectory for traceability."""
        try:
            rel = path.relative_to(self.dataset_dir)
            return str(rel).replace("\\", "/")
        except ValueError:
            return path.name

    def _load_pdf(self, path: Path) -> list[Document]:
        """Extract text and tables from a PDF, page by page."""
        doc = fitz.open(str(path))
        documents: list[Document] = []
        source = self._source_label(path)

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()
            if not text:
                continue

            metadata = {
                "source": source,
                "file_type": "pdf",
                "page_number": page_num + 1,
                "total_pages": len(doc),
                "element_type": "text",
            }
            documents.append(Document(page_content=text, metadata=metadata))

            try:
                tables = page.find_tables()
                for table_idx, table in enumerate(tables):
                    table_df = table.to_pandas()
                    table_text = table_df.to_string(index=False)
                    if table_text.strip():
                        table_meta = {
                            "source": source,
                            "file_type": "pdf",
                            "page_number": page_num + 1,
                            "total_pages": len(doc),
                            "element_type": "table",
                            "table_index": table_idx,
                        }
                        documents.append(
                            Document(page_content=table_text, metadata=table_meta)
                        )
            except Exception:
                pass

        doc.close()
        return documents

    def _load_docx(self, path: Path) -> list[Document]:
        """Extract paragraphs and tables from a Word document."""
        doc = DocxDocument(str(path))
        documents: list[Document] = []
        source = self._source_label(path)
        current_section = "Introduction"
        section_text_parts: list[str] = []
        section_start = True

        def _flush_section():
            nonlocal section_text_parts, section_start
            text = "\n".join(section_text_parts).strip()
            if text:
                documents.append(Document(
                    page_content=text,
                    metadata={
                        "source": source,
                        "file_type": "docx",
                        "section_title": current_section,
                        "element_type": "text",
                    },
                ))
            section_text_parts = []
            section_start = True

        for element in doc.element.body:
            tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag

            if tag == "p":
                para = None
                for p in doc.paragraphs:
                    if p._element is element:
                        para = p
                        break
                if para is None:
                    continue

                style_name = para.style.name if para.style else ""
                if style_name.startswith("Heading"):
                    _flush_section()
                    current_section = para.text.strip() or current_section
                elif para.text.strip():
                    section_text_parts.append(para.text.strip())

            elif tag == "tbl":
                for table in doc.tables:
                    if table._element is element:
                        rows = []
                        for row in table.rows:
                            cells = [cell.text.strip() for cell in row.cells]
                            rows.append(cells)

                        if rows:
                            header = rows[0]
                            data_rows = rows[1:] if len(rows) > 1 else []
                            try:
                                df = pd.DataFrame(data_rows, columns=header)
                                table_text = df.to_string(index=False)
                            except Exception:
                                table_text = "\n".join(
                                    [" | ".join(r) for r in rows]
                                )
                            documents.append(Document(
                                page_content=table_text,
                                metadata={
                                    "source": source,
                                    "file_type": "docx",
                                    "section_title": current_section,
                                    "element_type": "table",
                                },
                            ))
                        break

        _flush_section()
        return documents

    def _load_image(self, path: Path, llm) -> Document:
        """Use a vision LLM to generate a text description of an image."""
        with open(path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode()

        ext = path.suffix.lower()
        mime_map = {".png": "image/png", ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg", ".gif": "image/gif",
                    ".webp": "image/webp"}
        mime_type = mime_map.get(ext, "image/png")

        message = HumanMessage(content=[
            {"type": "text", "text": IMAGE_DESCRIPTION_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
        ])

        response = llm.invoke([message])
        description = response.content

        return Document(
            page_content=description,
            metadata={
                "source": self._source_label(path),
                "file_type": "image",
                "element_type": "image_description",
            },
        )
