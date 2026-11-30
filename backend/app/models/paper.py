"""
SQLAlchemy ORM models for the paper management system.
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import relationship

from app.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _gen_uuid() -> uuid.UUID:
    return uuid.uuid4()


class Paper(Base):
    """Core paper metadata table."""

    __tablename__ = "papers"

    id = Column(UUID(as_uuid=True), primary_key=True, default=_gen_uuid)
    paper_id = Column(String(64), unique=True, nullable=False, index=True)
    title = Column(Text, nullable=False, index=True)
    authors = Column(ARRAY(Text), nullable=False, default=list)
    abstract = Column(Text, nullable=True)
    keywords = Column(ARRAY(Text), nullable=True, default=list)
    year = Column(Integer, nullable=True)
    topics = Column(ARRAY(Text), nullable=True, default=list)
    doi = Column(String(256), nullable=True, unique=True, index=True)
    source = Column(String(256), nullable=True)

    # File information
    file_path = Column(Text, nullable=False)
    file_name = Column(Text, nullable=False)
    file_hash = Column(String(64), nullable=False, unique=True, index=True)
    file_size_bytes = Column(Integer, nullable=True)
    page_count = Column(Integer, nullable=True)

    # Processing status
    status = Column(
        String(32),
        nullable=False,
        default="uploaded",
        comment="uploaded | parsing | parsed | failed",
    )
    error_message = Column(Text, nullable=True)
    parser_used = Column(String(32), nullable=True)

    # Phase 5: Structured 12-dimension paper analysis
    analysis = Column(JSONB, nullable=True)
    analysis_updated_at = Column(DateTime(timezone=True), nullable=True)

    # Timestamps
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    # Relationships
    sections = relationship(
        "Section",
        back_populates="paper",
        cascade="all, delete-orphan",
        order_by="Section.order_index",
    )
    references = relationship(
        "Reference",
        back_populates="paper",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Paper(paper_id={self.paper_id!r}, title={self.title!r})>"


class Section(Base):
    """
    Hierarchical document sections preserving paper structure.

    Each section retains its level (1=top heading, 2=subheading, ...),
    its parent section (for tree reconstruction), and the page it appears on.
    """

    __tablename__ = "sections"

    id = Column(UUID(as_uuid=True), primary_key=True, default=_gen_uuid)
    paper_id = Column(
        UUID(as_uuid=True),
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    parent_id = Column(
        UUID(as_uuid=True),
        ForeignKey("sections.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    # Section metadata
    heading = Column(Text, nullable=False)
    level = Column(Integer, nullable=False, comment="Heading depth: 1, 2, 3, ...")
    section_number = Column(String(32), nullable=True, comment="e.g. '3.2'")
    order_index = Column(Integer, nullable=False, comment="Global ordering within the paper")
    page_start = Column(Integer, nullable=True)
    page_end = Column(Integer, nullable=True)

    # Content
    content = Column(Text, nullable=True, comment="Full text content of this section")
    content_type = Column(
        String(32),
        nullable=False,
        default="text",
        comment="text | table | equation | figure_caption",
    )
    content_metadata = Column(
        JSONB,
        nullable=True,
        comment="Extra structured data: table cells, equation LaTeX, etc.",
    )

    # Timestamps
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    paper = relationship("Paper", back_populates="sections")
    children = relationship(
        "Section",
        backref="parent",  # type: ignore[arg-type]
        remote_side=[id],
        cascade="all, delete-orphan",
        single_parent=True,
    )

    __table_args__ = (UniqueConstraint("paper_id", "order_index", name="uq_section_order"),)

    def __repr__(self) -> str:
        return f"<Section(heading={self.heading!r}, level={self.level})>"


class Reference(Base):
    """References / bibliography entries extracted from a paper."""

    __tablename__ = "references"

    id = Column(UUID(as_uuid=True), primary_key=True, default=_gen_uuid)
    paper_id = Column(
        UUID(as_uuid=True),
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Reference details
    ref_index = Column(Integer, nullable=True, comment="Position in reference list")
    raw_text = Column(Text, nullable=False)
    title = Column(Text, nullable=True)
    authors = Column(ARRAY(Text), nullable=True)
    year = Column(Integer, nullable=True)
    doi = Column(String(256), nullable=True)
    venue = Column(Text, nullable=True)

    # Timestamps
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    # Relationships
    paper = relationship("Paper", back_populates="references")

    def __repr__(self) -> str:
        return f"<Reference(title={self.title!r})>"
