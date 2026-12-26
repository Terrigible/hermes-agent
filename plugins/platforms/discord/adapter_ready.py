"""When ``connect()`` may report a Discord client as ready."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from gateway.platforms.helpers import cancel_task


def release_when_guilds_arrive(client: Any, intents: Any, ready_event: asyncio.Event) -> None:
    """Set *ready_event* once every guild that READY listed has arrived.

    discord.py cannot tell when its GUILD_CREATE stream ends, so ``on_ready`` fires only after 2 s without one. READY
    names every guild though, each ``unavailable`` until its GUILD_CREATE. ``on_ready`` keeps the rest of the startup
    work and still releases a bot that has no guild or one in an outage. With the Server Members intent it alone
    releases: allowlisted usernames are resolved there, from member lists that arrive after the guilds."""
    if intents.members:
        return

    async def on_guild_available(_guild: Any) -> None:
        if not any(guild.unavailable for guild in client.guilds):
            ready_event.set()

    client.event(on_guild_available)


async def wait_for_ready_or_bot_exit(
    ready_event: asyncio.Event, bot_task: asyncio.Task, timeout: Optional[float],
) -> None:
    """Wait until Discord is ready, or surface early bot startup failure (``Bot.start()`` errors
    would otherwise burn the full timeout on a dead task; racing preserves the exception)."""
    ready_task = asyncio.create_task(ready_event.wait())
    try:
        done, _pending = await asyncio.wait(
            {ready_task, bot_task}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            raise TimeoutError
        if bot_task in done:
            exc = bot_task.exception()
            if exc is not None:
                raise exc
            if not ready_task.done():
                raise RuntimeError("Discord bot task exited before ready")
        await ready_task
    finally:
        await cancel_task(ready_task)
