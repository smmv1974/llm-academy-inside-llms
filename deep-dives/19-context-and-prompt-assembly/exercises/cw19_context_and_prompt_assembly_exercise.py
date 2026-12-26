"""
LLM ACADEMY — Inside LLMs: Deep Dive 19
Token-Aware Priority Prompt Packer & Context Budgeting in Python
"""
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Dict, Optional, Callable

class Priority(IntEnum):
    MANDATORY = 1   # System rules, user query, output reserve (Never evict)
    HIGH = 2        # Top-ranked RAG evidence
    MEDIUM = 3      # Recent conversational history
    LOW = 4         # Secondary background evidence / older history

@dataclass
class ContextBlock:
    name: str
    content: str
    priority: Priority
    source_id: Optional[str] = None
    token_count: int = 0

class PriorityContextPacker:
    """Packs multi-source prompt components into a fixed token budget with priority preservation."""
    def __init__(self, total_capacity: int, output_reserve: int, tokenizer_fn: Optional[Callable[[str], int]] = None):
        self.total_capacity = total_capacity
        self.output_reserve = output_reserve
        # Available budget for the input prompt
        self.prompt_capacity = total_capacity - output_reserve
        self.tokenizer = tokenizer_fn if tokenizer_fn is not None else self._mock_tokenizer
        self.blocks: List[ContextBlock] = []

    def _mock_tokenizer(self, text: str) -> int:
        # Whitespace mock tokenizer for standalone reproducibility
        return len(text.split())

    def add_block(self, name: str, content: str, priority: Priority, source_id: Optional[str] = None, explicit_tokens: Optional[int] = None):
        tokens = explicit_tokens if explicit_tokens is not None else self.tokenizer(content)
        self.blocks.append(ContextBlock(
            name=name,
            content=content,
            priority=priority,
            source_id=source_id,
            token_count=tokens
        ))

    def pack(self) -> Dict[str, any]:
        # 1. Separate mandatory from optional blocks
        # TODO: Separate mandatory and optional blocks, sort optional by priority, reject mandatory overflow and fit whole optional blocks within remaining prompt capacity.
        raise NotImplementedError("Implement PriorityContextPacker.pack")

# Verification Suite
if __name__ == '__main__':
    # 1. Canonical Worked Example Verification: Shared limit 4096
    total_capacity = 4096
    output_reserve = 512
    packer = PriorityContextPacker(total_capacity=total_capacity, output_reserve=output_reserve)

    # Core components
    packer.add_block("system_instructions", "Rules...", Priority.MANDATORY, explicit_tokens=300)
    packer.add_block("user_question", "How does...", Priority.MANDATORY, explicit_tokens=200)
    packer.add_block("template_overhead", "<|start|>", Priority.MANDATORY, explicit_tokens=84)
    packer.add_block("chat_history", "Turn 1..Turn 4", Priority.MEDIUM, explicit_tokens=600)
    packer.add_block("retrieved_evidence", "Docs chunk A...", Priority.HIGH, source_id="DOC_001", explicit_tokens=2400)

    result = packer.pack()

    print("Canonical Context Budget Verification:")
    print(f"  Total Capacity: {total_capacity} tokens")
    print(f"  Output Reserve: {result['output_reserve']} tokens")
    print(f"  Prompt Tokens: {result['prompt_tokens']} tokens")
    print(f"  Total Accounted: {result['total_system_tokens']} tokens")
    print(f"  Remaining Free: {result['remaining_unallocated']} tokens")

    assert result['total_system_tokens'] == 4096, f"Expected 4096, got {result['total_system_tokens']}"
    assert result['prompt_tokens'] == 3584, f"Expected 3584, got {result['prompt_tokens']}"
    assert result['remaining_unallocated'] == 0, f"Expected 0 unallocated, got {result['remaining_unallocated']}"
    print("Canonical Budget Arithmetic Verified: 4096 tokens balanced with 2400 evidence tokens.")

    # 2. Naive Truncation vs Priority Packing Comparison
    # Scenario: Oversized evidence (3000 tokens instead of 2400)
    packer_oversized = PriorityContextPacker(total_capacity=4096, output_reserve=512)
    packer_oversized.add_block("system_instructions", "System Guardrails", Priority.MANDATORY, explicit_tokens=300)
    packer_oversized.add_block("user_question", "User Query", Priority.MANDATORY, explicit_tokens=200)
    packer_oversized.add_block("template_overhead", "Delimiters", Priority.MANDATORY, explicit_tokens=84)
    packer_oversized.add_block("chat_history", "Long History", Priority.MEDIUM, explicit_tokens=600)
    packer_oversized.add_block("large_evidence", "Oversized Docs", Priority.HIGH, explicit_tokens=3000)

    res_over = packer_oversized.pack()
    print("\nOversized Context Packing Outcome:")
    print(f"  Accepted Blocks: {[b.name for b in res_over['accepted_blocks']]}")
    print(f"  Dropped Blocks: {[b.name for b in res_over['dropped_blocks']]}")

    # Under priority packing: Mandatory rules survived, lower priority evidence/history was safely shed
    assert any(b.name == "system_instructions" for b in res_over['accepted_blocks'])
    assert any(b.name == "user_question" for b in res_over['accepted_blocks'])
    print("Priority Packing Safety Invariant Verified: Mandatory instructions never dropped.")
