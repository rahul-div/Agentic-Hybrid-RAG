#!/usr/bin/env python3
"""
Conversation History Manager for Multi-Tenant Chat
Handles session-based conversation memory and context management
"""

import json
import logging
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from collections import defaultdict
import uuid

logger = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    """Individual chat message."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata or {},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatMessage":
        """Create from dictionary."""
        return cls(
            role=data["role"],
            content=data["content"],
            timestamp=datetime.fromisoformat(data["timestamp"])
            if isinstance(data["timestamp"], str)
            else data["timestamp"],
            metadata=data.get("metadata", {}),
        )


class ConversationHistoryManager:
    """Manages conversation history for chat sessions."""

    def __init__(
        self, max_session_age_hours: int = 24, max_messages_per_session: int = 100
    ):
        """
        Initialize conversation history manager.

        Args:
            max_session_age_hours: Maximum age of a session before it's considered expired
            max_messages_per_session: Maximum number of messages to keep per session
        """
        self.max_session_age = timedelta(hours=max_session_age_hours)
        self.max_messages_per_session = max_messages_per_session

        # In-memory storage: {tenant_id: {session_id: [ChatMessage]}}
        self.conversations: Dict[str, Dict[str, List[ChatMessage]]] = defaultdict(
            lambda: defaultdict(list)
        )

        # Session metadata: {tenant_id: {session_id: {"created_at": datetime, "last_activity": datetime}}}
        self.session_metadata: Dict[str, Dict[str, Dict[str, datetime]]] = defaultdict(
            lambda: defaultdict(dict)
        )

        logger.info("ConversationHistoryManager initialized")

    async def add_message(
        self,
        tenant_id: str,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a message to the conversation history."""

        message = ChatMessage(
            role=role, content=content, timestamp=datetime.utcnow(), metadata=metadata
        )

        # Clean up old sessions first
        await self._cleanup_expired_sessions(tenant_id)

        # Add message to conversation
        self.conversations[tenant_id][session_id].append(message)

        # Update session metadata
        now = datetime.utcnow()
        if session_id not in self.session_metadata[tenant_id]:
            self.session_metadata[tenant_id][session_id]["created_at"] = now
        self.session_metadata[tenant_id][session_id]["last_activity"] = now

        # Trim conversation if it's too long
        if (
            len(self.conversations[tenant_id][session_id])
            > self.max_messages_per_session
        ):
            # Keep the most recent messages
            self.conversations[tenant_id][session_id] = self.conversations[tenant_id][
                session_id
            ][-self.max_messages_per_session :]

        logger.info(
            f"Added {role} message to session {session_id} for tenant {tenant_id}"
        )

    async def get_conversation_history(
        self, tenant_id: str, session_id: str, max_messages: int = 10
    ) -> List[ChatMessage]:
        """Get conversation history for a session."""

        # Clean up old sessions first
        await self._cleanup_expired_sessions(tenant_id)

        messages = self.conversations[tenant_id].get(session_id, [])

        # Return the most recent messages
        return messages[-max_messages:] if messages else []

    async def get_conversation_context(
        self, tenant_id: str, session_id: str, max_messages: int = 10
    ) -> str:
        """Get conversation history formatted as context for the agent."""

        messages = await self.get_conversation_history(
            tenant_id, session_id, max_messages
        )

        if not messages:
            return ""

        context_parts = ["Previous conversation:"]
        for msg in messages:
            role_label = "Human" if msg.role == "user" else "Assistant"
            context_parts.append(f"{role_label}: {msg.content}")

        return "\n".join(context_parts)

    async def get_session_info(self, tenant_id: str, session_id: str) -> Dict[str, Any]:
        """Get information about a session."""

        messages = self.conversations[tenant_id].get(session_id, [])
        metadata = self.session_metadata[tenant_id].get(session_id, {})

        return {
            "session_id": session_id,
            "tenant_id": tenant_id,
            "message_count": len(messages),
            "created_at": metadata.get("created_at"),
            "last_activity": metadata.get("last_activity"),
            "is_active": len(messages) > 0,
        }

    async def list_sessions(self, tenant_id: str) -> List[Dict[str, Any]]:
        """List all active sessions for a tenant."""

        await self._cleanup_expired_sessions(tenant_id)

        sessions = []
        for session_id in self.conversations[tenant_id]:
            session_info = await self.get_session_info(tenant_id, session_id)
            sessions.append(session_info)

        # Sort by last activity, most recent first
        sessions.sort(key=lambda x: x.get("last_activity", datetime.min), reverse=True)
        return sessions

    async def clear_session(self, tenant_id: str, session_id: str) -> bool:
        """Clear a specific session."""

        if session_id in self.conversations[tenant_id]:
            del self.conversations[tenant_id][session_id]
            if session_id in self.session_metadata[tenant_id]:
                del self.session_metadata[tenant_id][session_id]
            logger.info(f"Cleared session {session_id} for tenant {tenant_id}")
            return True
        return False

    async def clear_tenant_sessions(self, tenant_id: str) -> int:
        """Clear all sessions for a tenant."""

        session_count = len(self.conversations[tenant_id])
        self.conversations[tenant_id].clear()
        self.session_metadata[tenant_id].clear()
        logger.info(f"Cleared {session_count} sessions for tenant {tenant_id}")
        return session_count

    async def _cleanup_expired_sessions(self, tenant_id: str) -> None:
        """Remove expired sessions."""

        now = datetime.utcnow()
        expired_sessions = []

        for session_id, metadata in self.session_metadata[tenant_id].items():
            last_activity = metadata.get("last_activity", datetime.min)
            if now - last_activity > self.max_session_age:
                expired_sessions.append(session_id)

        for session_id in expired_sessions:
            await self.clear_session(tenant_id, session_id)

        if expired_sessions:
            logger.info(
                f"Cleaned up {len(expired_sessions)} expired sessions for tenant {tenant_id}"
            )

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about conversation storage."""

        total_tenants = len(self.conversations)
        total_sessions = sum(len(sessions) for sessions in self.conversations.values())
        total_messages = sum(
            len(messages)
            for tenant_sessions in self.conversations.values()
            for messages in tenant_sessions.values()
        )

        return {
            "total_tenants": total_tenants,
            "total_sessions": total_sessions,
            "total_messages": total_messages,
            "max_session_age_hours": self.max_session_age.total_seconds() / 3600,
            "max_messages_per_session": self.max_messages_per_session,
        }


# Global conversation history manager instance
conversation_manager = ConversationHistoryManager()


async def get_conversation_manager() -> ConversationHistoryManager:
    """Get the global conversation history manager instance."""
    return conversation_manager
