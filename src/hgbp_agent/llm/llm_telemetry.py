from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class LLMCallRecord:
    index: int
    module: str
    phase: str

    client: str
    model: str

    duration_seconds: float

    temperature: float
    top_p: float
    max_tokens: int
    reasoning_effort: str

    prompt_chars: int
    response_chars: int

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    success: bool = True
    error: str | None = None


@dataclass
class LLMTelemetry:
    calls: list[LLMCallRecord] = field(
        default_factory=list
    )

    def add(
        self,
        *,
        module: str,
        phase: str,
        client: str,
        model: str,
        duration_seconds: float,
        temperature: float,
        top_p: float,
        max_tokens: int,
        reasoning_effort: str,
        prompt_chars: int,
        response_chars: int,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        success: bool = True,
        error: str | None = None,
    ) -> None:
        self.calls.append(
            LLMCallRecord(
                index=len(self.calls) + 1,
                module=module,
                phase=phase,
                client=client,
                model=model,
                duration_seconds=duration_seconds,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                prompt_chars=prompt_chars,
                response_chars=response_chars,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                success=success,
                error=error,
            )
        )

    def to_dicts(self) -> list[dict[str, object]]:
        return [
            asdict(call)
            for call in self.calls
        ]

    def summary(self) -> dict[str, object]:
        return {
            "overall": self._summarize(self.calls),
            "agent": self._summarize(
                [
                    call
                    for call in self.calls
                    if call.phase == "agent"
                ]
            ),
            "evaluation": self._summarize(
                [
                    call
                    for call in self.calls
                    if call.phase == "evaluation"
                ]
            ),
            "by_module": {
                module: self._summarize(
                    [
                        call
                        for call in self.calls
                        if call.module == module
                    ]
                )
                for module in sorted(
                    {
                        call.module
                        for call in self.calls
                    }
                )
            },
        }

    @staticmethod
    def _summarize(
        calls: list[LLMCallRecord],
    ) -> dict[str, object]:
        return {
            "call_count": len(calls),
            "runtime_seconds": sum(
                call.duration_seconds
                for call in calls
            ),
            "prompt_tokens": (
                sum(
                    call.prompt_tokens
                    for call in calls
                    if call.prompt_tokens is not None
                )
                if calls
                and all(
                    call.prompt_tokens is not None
                    for call in calls
                )
                else None
            ),
            "completion_tokens": (
                sum(
                    call.completion_tokens
                    for call in calls
                    if call.completion_tokens is not None
                )
                if calls
                and all(
                    call.completion_tokens is not None
                    for call in calls
                )
                else None
            ),
            "total_tokens": (
                sum(
                    call.total_tokens
                    for call in calls
                    if call.total_tokens is not None
                )
                if calls
                and all(
                    call.total_tokens is not None
                    for call in calls
                )
                else None
            ),
        }