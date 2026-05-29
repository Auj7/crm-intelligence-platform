"""
Taxonomy Loader — Parses the CRM Taxonomy Dictionary (Word) into JSON.

Structure:
- First table: 21 Sectors with definitions
- Following tables: Categories grouped by topic (Digital, Municipal, Healthcare...)

Usage:
    from backend.data.taxonomy_loader import Taxonomy
    tax = Taxonomy.load()
    print(tax.sector_names)
    print(tax.get_categories_for_group("Healthcare"))
"""

import json
import re
from pathlib import Path

from docx import Document
from pydantic import BaseModel, Field

from backend.core.config import get_absolute_path, get_settings
from backend.utils.logger import get_logger

log = get_logger(__name__)


# ============================================================
# Data Models
# ============================================================

class TaxonomyEntry(BaseModel):
    """Single entry (sector or category)."""
    name: str
    definition: str
    group: str | None = None  # Categories belong to a group


class Taxonomy(BaseModel):
    """Complete taxonomy structure."""
    sectors: list[TaxonomyEntry] = Field(default_factory=list)
    categories: list[TaxonomyEntry] = Field(default_factory=list)
    category_groups: dict[str, list[str]] = Field(default_factory=dict)

    # ----- Convenience accessors -----

    @property
    def sector_names(self) -> list[str]:
        return [s.name for s in self.sectors]

    @property
    def category_names(self) -> list[str]:
        return sorted({c.name for c in self.categories})

    def get_sector(self, name: str) -> TaxonomyEntry | None:
        return next((s for s in self.sectors if s.name == name), None)

    def get_category(self, name: str) -> TaxonomyEntry | None:
        return next((c for c in self.categories if c.name == name), None)

    def get_categories_for_group(self, group: str) -> list[TaxonomyEntry]:
        return [c for c in self.categories if c.group == group]

    # ----- Prompt formatting -----

    def format_sectors_for_prompt(self) -> str:
        """Format sectors as numbered list for LLM."""
        return "\n".join(
            f"{i}. **{s.name}**: {s.definition}"
            for i, s in enumerate(self.sectors, 1)
        )

    def format_categories_for_prompt(self, group: str | None = None) -> str:
        """Format categories as numbered list, optionally filtered to a group."""
        cats = self.get_categories_for_group(group) if group else self.categories
        lines = []
        for i, c in enumerate(cats, 1):
            label = f" [{c.group}]" if c.group and not group else ""
            lines.append(f"{i}. **{c.name}**{label}: {c.definition}")
        return "\n".join(lines)

    # ----- Persistence -----

    def save_json(self, path: Path | None = None) -> Path:
        if path is None:
            path = get_absolute_path(get_settings().paths.taxonomy_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, ensure_ascii=False, indent=2)
        log.info(f"✓ Taxonomy saved to {path}")
        return path

    @classmethod
    def load(cls, force_rebuild: bool = False) -> "Taxonomy":
        """Load from JSON cache, or build from .docx if missing."""
        settings = get_settings()
        json_path = get_absolute_path(settings.paths.taxonomy_json)
        docx_path = get_absolute_path(settings.paths.taxonomy_source)

        if json_path.exists() and not force_rebuild:
            log.info(f"Loading taxonomy from JSON: {json_path.name}")
            with open(json_path, encoding="utf-8") as f:
                return cls(**json.load(f))

        if not docx_path.exists():
            raise FileNotFoundError(
                f"Taxonomy source not found: {docx_path}\n"
                f"Please place CRM_Taxonomy_Dictionary.docx in data/taxonomy/"
            )

        log.info(f"Building taxonomy from: {docx_path.name}")
        taxonomy = TaxonomyParser.parse_docx(docx_path)
        taxonomy.save_json(json_path)
        return taxonomy


# ============================================================
# Parser
# ============================================================

class TaxonomyParser:
    """Extracts sectors and categories from the .docx file."""

    @staticmethod
    def parse_docx(docx_path: Path) -> Taxonomy:
        doc = Document(str(docx_path))
        taxonomy = Taxonomy()

        elements = TaxonomyParser._iter_block_items(doc)
        current_group = None
        is_first_table = True

        for elem_type, elem in elements:
            if elem_type == "paragraph":
                text = elem.text.strip()
                if TaxonomyParser._is_group_heading(text):
                    current_group = TaxonomyParser._extract_group_name(text)
                    log.debug(f"Found group: {current_group}")
            elif elem_type == "table":
                if is_first_table:
                    sectors = TaxonomyParser._parse_table(elem, "sector")
                    taxonomy.sectors.extend(sectors)
                    log.info(f"Parsed {len(sectors)} sectors")
                    is_first_table = False
                else:
                    if current_group:
                        cats = TaxonomyParser._parse_table(elem, "category", current_group)
                        taxonomy.categories.extend(cats)
                        taxonomy.category_groups[current_group] = [c.name for c in cats]
                        log.info(f"Parsed {len(cats)} categories for '{current_group}'")

        log.info(
            f"✓ Taxonomy: {len(taxonomy.sectors)} sectors, "
            f"{len(taxonomy.categories)} categories, "
            f"{len(taxonomy.category_groups)} groups"
        )
        return taxonomy

    @staticmethod
    def _iter_block_items(doc):
        """Iterate body in order, yielding (type, element)."""
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        for child in doc.element.body.iterchildren():
            if child.tag == qn("w:p"):
                yield ("paragraph", Paragraph(child, doc))
            elif child.tag == qn("w:tbl"):
                yield ("table", Table(child, doc))

    @staticmethod
    def _is_group_heading(text: str) -> bool:
        if not text:
            return False
        return (
            "Categories" in text
            and len(text) < 80
            and not text.startswith("Standard")
            and "Definitions" not in text
        )

    @staticmethod
    def _extract_group_name(text: str) -> str:
        name = re.sub(r"\s*Categories\s*$", "", text).strip()
        return re.sub(r"\*+", "", name).strip()

    @staticmethod
    def _parse_table(table, entry_type: str, group: str | None = None) -> list[TaxonomyEntry]:
        entries = []
        for row in list(table.rows)[1:]:  # Skip header
            cells = row.cells
            if len(cells) < 2:
                continue
            name = cells[0].text.strip()
            definition = cells[1].text.strip()
            if not name or not definition:
                continue
            if name.lower() in ("sector", "category"):
                continue
            entries.append(TaxonomyEntry(name=name, definition=definition, group=group))
        return entries


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    print("Building taxonomy...")
    tax = Taxonomy.load(force_rebuild=True)

    print(f"\n✓ {len(tax.sectors)} sectors:")
    for s in tax.sectors[:3]:
        print(f"  - {s.name}: {s.definition[:60]}...")

    print(f"\n✓ {len(tax.categories)} categories in {len(tax.category_groups)} groups:")
    for group, cats in tax.category_groups.items():
        print(f"  [{group}]: {len(cats)} categories")

    print("\n✅ Taxonomy loader working!")
