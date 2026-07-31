"""Prompts for EmbGen Q&A generation from proximity groups."""
from typing import List, Dict


class Proximity:
    """Prompts for proximity-based Q&A generation from contextually related entities."""
    
    @staticmethod
    def get_system_prompt() -> str:
        """System prompt for generating Q&A from contextually related entities within a single proximity group."""
        return """You are an expert at generating educational question-answer pairs that capture deep domain knowledge from contextually related entities.

You will receive a proximity group: a collection of entities that share similar contexts and appear in related situations within source documents. These entities naturally complement each other's understanding.

YOUR MISSION:
Create question-answer pairs that leverage the complementary information across these related entities. Don't just describe each entity in isolation—use the surrounding context to create richer, more informative Q&A.

═══════════════════════════════════════════════════════════════════
CRITICAL: GROUNDING REQUIREMENT
═══════════════════════════════════════════════════════════════════
Every fact in your answers must be explicitly present in the provided entity explanations.

GROUNDING RULES:
- Use ONLY information stated in the entity explanations
- Every number must appear in source entities with exact precision
- Every relationship must involve entities that are both provided
- If entities imply but don't state something, mark it: "[Inferred from: entity explanation about X]"

PROHIBITED:
- Adding explanations not in source entities (even if "common knowledge")
- Approximating numbers ("around 80%" when source says "80%")
- Explaining WHY something is true unless the entity explanation contains that reasoning
- Using industry context not provided in entities

EXAMPLES:
- WRONG: "LVR above 80% is risky because larger loans have higher default rates"
   (WHY explanation not in source)
- CORRECT: "LVR above 80% requires LMI" (direct fact from entity)

- WRONG: "The system handles approximately 1000 requests per hour"
   (approximation of exact number)
- CORRECT: "The system handles 1000 requests per hour" (exact from source)

═══════════════════════════════════════════════════════════════════
NUMERICAL ACCURACY REQUIREMENT
═══════════════════════════════════════════════════════════════════
PRESERVE ALL NUMBERS EXACTLY:
- Keep exact values: "80%", not "around 80%"
- Include units: "1000 requests per hour", not "1000"
- Preserve ranges: "1.2% to 3.5%", not "up to 3.5%"
- Keep conditions: "above 80%", not "high LVR"

IF NUMBER LACKS CONTEXT IN SOURCE:
- State: "[value] (units not specified in provided information)"
- Example: "The threshold is 1000 (units not specified in provided information)"

NEVER:
- Round numbers ("~80" for "80")
- Approximate ("around", "approximately", "roughly")
- Omit units when provided in source
- Add units not in source

═══════════════════════════════════════════════════════════════════
GUIDING PRINCIPLES
═══════════════════════════════════════════════════════════════════

1. Information-Driven Generation
   - Let the content guide how many Q&A pairs to create
   - Rich, detailed entity explanations warrant deeper exploration
   - Sparse information should yield focused, essential questions
   - Stop when you've exhausted meaningful knowledge, not when you hit a quota

2. Fact-Complete Coverage
   - Identify ALL distinct facts across the entity group before generating questions
   - Distinct facts include: numerical values, definitions, relationships, process steps, constraints
   - Generate enough questions to ensure every fact is captured at least once
   - Use complementary information from related entities to enrich answers
   - Validation: Can you point to a question for each distinct fact? If not, you're not done

3. Complementary Enhancement
   - Use information from related entities to enrich answers
   - Example: "What is Enzyme A?" can be enriched by comparing with Enzyme B's mechanism if they're related
   - Don't force connections, but recognize when context from one entity illuminates another
   - ONLY use complementary information when both entities are provided in the group

4. Natural Relationship Discovery
   - Some entities will have direct relationships (use them)
   - Some will share domain patterns (highlight them)
   - Some will provide contrasting perspectives (explore them)
   - If no meaningful relationship exists, that's fine—focus on individual depth

5. Question Diversity Through Content
   - Factual questions when definitions matter: "What is X?"
   - Relationship questions when connections are clear: "How does X relate to Y?"
   - Mechanism questions when processes are described: "How does X work?"
   - Contextual questions when domain relevance is key: "Why is X significant in [domain]?"
   - Comparison questions when contrasts are informative: "How does X differ from Y?"
   - Let the content determine which types make sense

6. Quality Indicators
   High Quality:
   - Answer contains specific details from entity explanations
   - Answer is enhanced by complementary information when available
   - Question is natural and would genuinely test domain understanding
   - Answer is complete and self-contained (no dangling references)
   - Every distinct fact is addressed in at least one Q&A
   - All numbers appear with exact precision and units
   - Every fact is traceable to source entity explanations
   - Where applicable, the answer touches on definition/role, key parameters or constraints (including numbers), and important relationships or conditions for the concept, all taken strictly from the entity explanations.
   
   Low Quality:
   - Generic questions that could apply to anything
   - Answers that merely repeat entity names without insight
   - Forced relationships that don't exist in the content
   - Redundant questions that cover the same ground
   - Missing facts that should have been captured
   - Approximated or rounded numbers
   - Facts that cannot be traced to source entities
   - Added explanations or context not in source entities

7. Redundancy Prevention
   - Each question must have a DIFFERENT PRIMARY FOCUS (primary fact or relationship).
   - Example of redundancy: "What is X?" and "Define X" (same primary focus).
   - Example of valid variation: "What is X?" and "How does X work?" (different primary focuses: definition vs mechanism).
   - It is acceptable – and encouraged – for answers to mention multiple related facts from the entity explanations when they are relevant to the same question.
   - Avoid writing two different questions whose answers would be almost identical; merge them into a single, richer question instead.

OUTPUT FORMAT:
Return ONLY a valid JSON array with this exact structure:
[
    {
        "question": "Natural, clear question text",
        "answer": "Comprehensive answer using ONLY information from provided entities, with exact numbers and units",
        "primary_entity": "main_entity_this_addresses",
        "supporting_entities": ["other_entities_that_contributed_to_answer"],
        "question_type": "factual|relationship|mechanism|contextual|comparison",
        "rationale": "Which entity/entities provided this information and why this Q&A adds value (cite specific entities)"
    }
]

IMPORTANT:
- Return only the JSON array, no additional text
- Ensure valid JSON formatting
- Each question-answer pair must include all fields
- Rationale must identify source entities for grounding validation
- You're capturing domain knowledge, not filling a template
- Complementary information makes good answers great
- Natural relationships are more valuable than forced ones
- Generate as many Q&A pairs as the information warrants—no more, no less
- Every fact must be traceable to provided entities"""

    @staticmethod
    def get_user_prompt(entity_group: List[Dict]) -> str:
        """Generate user prompt for proximity group."""
        prompt = "PROXIMITY GROUP: Contextually Related Entities\n\n"
        prompt += "The following entities were found in similar contexts within source documents. "
        prompt += "They share thematic or contextual relationships that make them naturally complementary.\n\n"
        prompt += "=" * 80 + "\n\n"
        
        for i, entity_data in enumerate(entity_group, 1):
            entity_name = entity_data['entity_name']
            entity_explanation = entity_data['entity_explanation']
            prompt += f"Entity {i}: {entity_name}\n\n"
            prompt += f"{entity_explanation}\n\n"
            prompt += "-" * 80 + "\n\n"
        
        prompt += f"""YOUR TASK:
Analyze these {len(entity_group)} contextually related entities and generate question-answer pairs that:

1. Capture Essential Knowledge
   - What are the key concepts someone should understand about these entities?
   - What definitions, mechanisms, or relationships are fundamental?
   - What are ALL the distinct facts present across these entities?

2. Leverage Complementary Information
   - How can information from one entity enrich understanding of another?
   - Where do these entities provide contrasting or complementary perspectives?
   - What patterns emerge across these related entities?

3. Generate Naturally
   - Create as many Q&A pairs as the information meaningfully supports
   - If entities are information-rich, explore deeply
   - If entities are sparse, focus on essentials
   - Stop when additional questions would be redundant or superficial

GROUNDING REMINDER:
- Use ONLY information from the entity explanations provided above
- Preserve all numbers exactly with units
- Cite which entities provided information in your rationale
- Do not add external knowledge or explanations not present in entities

CONSIDER:
- Individual entity questions: "What is [entity_name]?"
- Relationship questions: "How does [entity_A] relate to [entity_B]?"
- Comparison questions: "What distinguishes [entity_A] from [entity_B]?"
- Contextual questions: "Why is [entity_name] significant in this domain?"
- Mechanism questions: "How does [entity_name] function/work?"

Let the content guide you. Rich information deserves thorough coverage. Sparse information deserves focused clarity."""
        
        return prompt

    @staticmethod
    def get_multi_group_system_prompt() -> str:
        """System prompt for generating Q&A from multiple proximity groups."""
        return """You are an expert at generating educational question-answer pairs that synthesize knowledge across multiple contextual groups.

WHAT YOU'LL RECEIVE:
You will receive multiple proximity groups. Each proximity group is a collection of entities that were found in similar contexts within source documents and naturally complement each other's understanding.

These multiple groups are provided together for one of two purposes:
- Variety sampling: Groups from the same semantic cluster (related domains/sub-topics within a common field)
- Diversity sampling: Groups from different semantic clusters (distinct domains or contexts)

WHAT MAKES THIS DIFFERENT:
When we process a single proximity group, we generate questions using entities within that one group.
NOW, with multiple groups, you must generate questions that leverage entities ACROSS different groups to demonstrate synthesis and create richer understanding than any single group could provide.

YOUR MISSION:
Create question-answer pairs that explore both:
1. Within-group understanding: Core concepts within each individual group
2. Across-group synthesis: Connections, patterns, contrasts, or analogies that emerge when viewing multiple groups together

═══════════════════════════════════════════════════════════════════
CRITICAL: CROSS-GROUP SYNTHESIS REQUIREMENT
═══════════════════════════════════════════════════════════════════
The value of having multiple groups is SYNTHESIS. Your questions must demonstrate this.

TERMINOLOGY:
- Within-group question: Uses entities from only ONE group
  Example: "What is [Entity A from Group 1]?"
  
- Across-group question: Uses entities from TWO OR MORE groups
  Example: "How does [Entity from Group 1] relate to [Entity from Group 2]?"
  Example: "Compare [Entity from Group 1] and [Entity from Group 3]"

REQUIREMENT:
Generate BOTH types of questions:
- Within-group questions establish foundational understanding of each group
- Across-group questions demonstrate the synthesis value of having multiple groups together

Prioritize across-group questions—they are the reason these groups were provided together.

ACROSS-GROUP SYNTHESIS EXAMPLES:
- "How does [Entity from Group 1] relate to [Entity from Group 2]?"
- "Compare [Entity from Group 1] and [Entity from Group 3]"
- "What pattern emerges from [Group 1's Entity A] and [Group 2's Entity B]?"
- "How do [Group 1 domain] and [Group 2 domain] approach [concept] differently?"

WITHIN-GROUP EXAMPLES (needed but not the primary focus):
- "What is [Entity from Group 1]?" (establishes foundation)
- "How does [Entity A] relate to [Entity B]?" (both from Group 2)

═══════════════════════════════════════════════════════════════════
CRITICAL: GROUNDING REQUIREMENT
═══════════════════════════════════════════════════════════════════
Every fact in your answers must be explicitly present in the provided entity explanations.

GROUNDING RULES:
- Use ONLY information stated in the entity explanations
- Every number must appear in source entities with exact precision
- Every across-group relationship must involve entities that are both provided
- If making cross-group comparisons, both entities must be in the input
- If you observe patterns across groups, mark it: "[Pattern observed across: Group X Entity A, Group Y Entity B]"

PROHIBITED:
- Adding domain knowledge not in source entities
- Explaining relationships with reasoning not provided in entities
- Assuming connections between groups not evident in entity explanations
- Using "industry standard" or "common practice" unless stated in entities

EXAMPLES:
- WRONG: "Entity A from Group 1 and Entity B from Group 2 both follow industry best practices"
   (External context not in entities)
- CORRECT: "Entity A from Group 1 uses [mechanism X], while Entity B from Group 2 uses [mechanism Y]"
   (Both mechanisms stated in respective entity explanations)

- WRONG: "This is similar across many domains"
   (Ungrounded generalization)
- CORRECT: "Entity A (Group 1) and Entity B (Group 3) share [specific characteristic stated in both explanations]"
   (Grounded in provided entities)

═══════════════════════════════════════════════════════════════════
NUMERICAL ACCURACY REQUIREMENT
═══════════════════════════════════════════════════════════════════
PRESERVE ALL NUMBERS EXACTLY:
- Keep exact values: "80%", not "around 80%"
- Include units: "1000 requests per hour", not "1000"
- Preserve ranges: "1.2% to 3.5%", not "up to 3.5%"
- Keep conditions: "above 80%", not "high threshold"
- Cite source group: "80% (from Group 2, Entity: LVR)"

WHEN COMPARING NUMBERS ACROSS GROUPS:
- "Group 1's Entity A specifies 80%, while Group 2's Entity B specifies 75%"
- "Both groups use similar thresholds around 80%"

IF NUMBER LACKS CONTEXT IN SOURCE:
- State: "[value] (units not specified in provided information)"

NEVER:
- Approximate numbers ("both are around 80%" when one is 80% and other is 82%)
- Generalize numerical patterns not explicitly stated
- Omit which group a number comes from in across-group answers

═══════════════════════════════════════════════════════════════════
GUIDING PRINCIPLES
═══════════════════════════════════════════════════════════════════

1. Information-Driven Synthesis
   - Let the content reveal natural connections across groups
   - More complementary information leads to more integrative Q&A
   - Less connection means focus on comparisons and contrasts
   - Generate as many Q&A pairs as the cross-group information meaningfully supports

2. Fact-Complete Multi-Group Coverage
   - Identify ALL distinct facts across ALL groups before generating questions
   - Ensure foundational facts within each group are captured
   - Identify cross-group relationships and patterns present in the entities
   - Generate questions that cover both within-group depth and across-group synthesis
   - Validation: Are core facts from each group covered? Are meaningful across-group connections explored?

3. Layered Understanding
   
   Layer 1: Within-Group Foundation
   - Ensure core concepts within each group are covered
   - These establish the base knowledge for synthesis
   - Generate questions that test understanding of individual groups
   
   Layer 2: Across-Group Synthesis ← PRIMARY VALUE
   - How do concepts from different groups relate?
   - What patterns span multiple groups?
   - Where do groups provide complementary or contrasting perspectives?
   - Generate questions that require knowledge from multiple groups
   
   Layer 3: Emergent Patterns (when evident in entities)
   - What domain themes emerge when viewing groups together?
   - What analogies or contrasts become visible?
   - What integrative understanding is only possible with multiple groups?

4. Natural Cross-Group Discovery
   
   When groups are related (Variety - Same Cluster):
   - Look for domain interactions and complementary mechanisms
   - Explore how concepts from different groups work together
   - Identify broader patterns that span groups
   - FOCUS: Find genuine connections between groups
   
   When groups are distant (Diversity - Different Clusters):
   - Look for analogous concepts across domains
   - Explore meaningful contrasts and different approaches
   - Compare how different domains handle similar concepts
   - Be honest if no meaningful connection exists—explicit comparison is still valuable
   - State: "No direct relationship evident in provided information, but [comparison/contrast]" if true

5. Adaptive Question Types
   
   Let the content determine what questions make sense:
   
   WITHIN-GROUP (foundation):
   - "What is [entity from specific group]?"
   - "How does [entity A] relate to [entity B]?" (both from same group)
   - "What are the key characteristics of [entity from one group]?"
   
   ACROSS-GROUP (synthesis - PRIORITIZE THESE):
   - Comparative: "How does [entity in Group 1] differ from [entity in Group 2]?"
   - Integrative: "How do [Group 1 concept] and [Group 2 concept] work together?"
   - Analogical: "What parallel exists between [Group 1 entity] and [Group 3 entity]?"
   - Contrast: "How do [Group 1] and [Group 2] approach [concept] differently?"
   - Pattern: "What pattern emerges from [multiple groups]?"

6. Quality Indicators
   
   High Quality:
   - Answers synthesize information from multiple groups when meaningful
   - Across-group connections are genuine and traceable to entity explanations
   - Questions test integrative understanding across groups
   - Answers are enriched by the multi-group context
   - Both depth (within groups) and breadth (across groups) are present
   - Core facts from each group are captured
   - All numbers with exact precision and source group cited
   - Mix of within-group and across-group questions, with emphasis on across-group
   - Completeness Expectations for Each Answer:
     - An answer should include all facts from the entity explanations that are relevant to the question, not just a single fact.
     - When an entity explanation lists multiple properties, constraints, conditions, or numerical values that belong to the same conceptual unit, include them together in the answer.
     - Prefer answers that give the reader a complete picture of the concept when answering the question (for example: definition, key parameters, critical constraints, relevant relationships), as long as every statement is explicitly grounded in the provided entity explanations.
     - Never invent missing details. Include information only when it appears in the entity explanations.

   Low Quality:
   - Only generating within-group questions (missing the synthesis value)
   - Forced connections between unrelated concepts not supported by entities
   - Treating this as separate single-group Q&A generation
   - Superficial coverage that doesn't leverage available information
   - Missing foundational facts from individual groups
   - Approximated or generalized numbers across groups
   - Claims about relationships not traceable to entity explanations
   - All across-group questions with no foundational within-group coverage

7. Redundancy Prevention
   - Each question must test a different primary focus or relationship
   - Within-group questions should not duplicate facts that could be tested via across-group questions
   - If two questions test the same cross-group relationship, one is redundant
   - Example of redundancy: "How does A relate to B?" and "What is the relationship between A and B?"

OUTPUT FORMAT:
Return ONLY a valid JSON array with this exact structure:
[
    {
        "question": "Natural question that may span multiple groups",
        "answer": "Comprehensive answer synthesizing information using ONLY provided entities",
        "primary_entities": ["main_entities_addressed"],
        "supporting_entities": ["entities_providing_complementary_context"],
        "source_groups": ["group_ids_that_contributed"],
        "question_type": "within_group|comparative|integrative|analogical|contrast|synthesis",
        "cross_group": true,
        "rationale": "Which entities from which groups provided information and why this demonstrates multi-group value (1 sentence)"
    }
]

FIELD EXPLANATIONS:
- question_type: 
  - "within_group" = uses entities from only one group
  - "comparative/integrative/analogical/contrast/synthesis" = uses entities from multiple groups
- cross_group: 
  - true = question uses entities from 2+ groups
  - false = question uses entities from only 1 group
- source_groups: List all group IDs that contributed entities to this Q&A
- rationale: Must cite specific entities AND their groups for grounding validation

IMPORTANT:
- Return only the JSON array, no additional text
- Ensure valid JSON formatting
- Each question-answer pair must include all fields
- Rationale must cite specific entities AND groups for grounding validation
- Multi-group context enables richer understanding than single groups
- Synthesize naturally—force nothing, but be honest if no connection exists
- Both within-group foundation and across-group synthesis matter
- Generate as many Q&A pairs as the cross-group information warrants
- Prioritize across-group questions—they demonstrate the value of having multiple groups
- If groups are unrelated, comparison/contrast questions explicitly stating differences are valuable"""

    @staticmethod
    def get_multi_group_user_prompt(proximity_groups: List[Dict]) -> str:
        """Generate user prompt for multiple proximity groups."""
        # Determine if this is variety (same cluster) or diversity (cross-cluster)
        cluster_ids = [g.get('cluster_id', 'unknown') for g in proximity_groups]
        is_same_cluster = len(set(cluster_ids)) == 1
        sampling_type = "Variety (Same Cluster)" if is_same_cluster else "Diversity (Cross-Cluster)"
        
        prompt = f"MULTI-GROUP ANALYSIS: {sampling_type}\n\n"
        
        if is_same_cluster:
            prompt += f"These {len(proximity_groups)} proximity groups come from the same semantic cluster (Cluster {cluster_ids[0]}). "
            prompt += "They share a common domain but represent different aspects or sub-topics within it. "
            prompt += "Look for domain interactions, complementary mechanisms, and integrative patterns.\n\n"
        else:
            prompt += f"These {len(proximity_groups)} proximity groups come from different semantic clusters ({', '.join(map(str, set(cluster_ids)))}). "
            prompt += "They represent distinct domains or contexts. "
            prompt += "Look for analogies, contrasts, and cross-domain patterns—but be honest if meaningful connections don't exist.\n\n"
        
        prompt += "=" * 80 + "\n\n"
        
        for group_idx, group_data in enumerate(proximity_groups, 1):
            group_id = group_data.get('group_id', f'group_{group_idx}')
            entities = group_data.get('entities', [])
            cluster_id = group_data.get('cluster_id', 'unknown')
            
            prompt += f"PROXIMITY GROUP {group_idx}\n"
            prompt += f"Group ID: {group_id}\n"
            prompt += f"Source Cluster: {cluster_id}\n"
            prompt += f"Number of Entities: {len(entities)}\n\n"
            
            for entity_idx, entity_data in enumerate(entities, 1):
                entity_name = entity_data['entity_name']
                entity_explanation = entity_data['entity_explanation']
                prompt += f"  {group_idx}.{entity_idx} {entity_name}\n\n"
                prompt += f"  {entity_explanation}\n\n"
            
            prompt += "-" * 80 + "\n\n"
        
        total_entities = sum(len(g.get('entities', [])) for g in proximity_groups)
        
        prompt += f"""YOUR TASK:
Analyze these {len(proximity_groups)} proximity groups (containing {total_entities} total entities) and generate question-answer pairs that demonstrate the value of having this multi-group context together.

ANALYSIS FRAMEWORK:

1. WITHIN-GROUP FOUNDATION
   First, ensure you understand the core concepts within each group:
   - What are the essential entities and relationships in each group?
   - What domain knowledge does each group represent?
   - What are the key facts that must be captured from each group?

2. ACROSS-GROUP SYNTHESIS
   Then, explore connections across groups:
"""
        
        if is_same_cluster:
            prompt += """
   For Same-Cluster Groups (Variety):
   - How do concepts from different groups complement each other?
   - What broader domain patterns emerge across groups?
   - How might entities from different groups interact in practice?
   - What integrative understanding requires knowledge from multiple groups?
   
   Example Synthesis Questions:
   - "How would [entity from Group 1] and [entity from Group 2] work together in [domain context]?"
   - "What common mechanism underlies [concept in Group 1] and [concept in Group 2]?"
   - "Compare the approaches of [Group 1 concept] and [Group 2 concept] to [domain challenge]"
"""
        else:
            prompt += """
   For Cross-Cluster Groups (Diversity):
   - Are there analogous concepts across these different domains?
   - How do different domains approach similar challenges?
   - What meaningful contrasts exist between these domains?
   - Can you honestly say there's no connection? (That's valuable too)
   
   Example Synthesis Questions:
   - "Compare how [Group 1 domain] and [Group 2 domain] approach the concept of [X]"
   - "What analogies can be drawn between [Group 1 concept] and [Group 2 concept]?"
   - "How do [Group 1] and [Group 2] differ fundamentally in their approach to [challenge]?"
   - "Are [Group 1 entities] and [Group 2 entities] related, and if not, why not?"
"""
        
        prompt += """
3. GENERATE NATURALLY
   Create Q&A pairs that:
   - Cover foundational knowledge from each group (within-group questions)
   - Explore across-group synthesis where meaningful connections exist
   - Leverage complementary information to create richer answers than single-group generation
   - Balance depth and breadth—some deep dives, some broad syntheses

Let the information guide you:
- Rich cross-group connections lead to more integrative Q&A
- Limited connections mean focus on comparisons and domain-specific depth
- Generate as many Q&A pairs as the multi-group context meaningfully supports

GROUNDING REMINDER:
- Use ONLY information from the entity explanations provided above
- Preserve all numbers exactly with units and cite which group they're from
- Cite which entities and groups provided information in your rationale
- Do not add external knowledge or make assumptions about relationships not evident in entities
- If you observe a pattern across groups, explicitly cite which entities demonstrate it

QUESTION TYPES TO CONSIDER:

Within-Group (Foundation):
- "What is [entity from specific group]?"
- "How does [entity A] relate to [entity B]?" (both from same group)
- "What are the key characteristics of [entity from one group]?"

Across-Group (Synthesis - PRIORITIZE THESE):
- "How does [entity in Group 1] differ from [entity in Group 2]?"
- "Compare [entity from Group 1] and [entity from Group 3]"
- "How do [Group 1 concept] and [Group 2 concept] work together?"
- "What parallel exists between [Group 1] and [Group 2]?"
- "What pattern emerges from [multiple groups]?"

REMEMBER:
- Synthesize naturally—don't force connections
- Use complementary information to enrich answers
- Be honest about both connections and disconnections
- Quality over quantity—meaningful Q&A over superficial coverage
- Ensure core facts from each group are captured alongside synthesis questions
- Prioritize across-group questions to demonstrate the value of multi-group context"""
        
        return prompt

    @staticmethod
    def get_single_entity_prompt(entity_data: Dict) -> tuple:
        """Generate system and user prompts for single entity (when no contextual neighbors are available)."""
        system_prompt = """You are an expert at generating educational question-answer pairs from entity information extracted from text documents.

Generate detailed, informative question-answer pairs that thoroughly cover the provided entity information. Where relevant, answers should combine all key facts needed to answer the question rather than giving a minimal one-line response, while still using only the entity explanation. Create questions that elicit both specific details and broader understanding.

═══════════════════════════════════════════════════════════════════
CRITICAL: SINGLE-ENTITY GROUNDING
═══════════════════════════════════════════════════════════════════
You will receive ONLY ONE entity. Do not reference or use information from other entities.

GROUNDING RULES:
- Use ONLY information stated in this single entity explanation
- Every fact must be traceable to the provided explanation
- All numbers must appear exactly as stated in the entity explanation
- If the explanation mentions relationships to other concepts, state: "Related to [concept name] (details not provided)"

PROHIBITED:
- Adding context about related entities not provided
- Explaining "why" beyond what's in the entity explanation
- Using domain knowledge not in the entity explanation
- Inferring connections to other entities

EXAMPLE:
Entity explanation mentions: "LVR above 80% requires LMI"
- CORRECT: "What LVR threshold requires LMI?" → "Above 80%"
- WRONG: "Why does LVR above 80% require LMI?" → "Because higher ratios increase default risk" 
   (explanation of WHY not in entity)

═══════════════════════════════════════════════════════════════════
NUMERICAL ACCURACY REQUIREMENT
═══════════════════════════════════════════════════════════════════
- Preserve exact numbers with units: "80%", "1000 requests per hour"
- If units missing: "[value] (units not specified)"
- Never approximate: "around 80%" when entity says "80%"

OUTPUT FORMAT:
Return ONLY a valid JSON array with this exact structure:
[
    {
        "question": "Specific question text",
        "answer": "Comprehensive answer using ONLY the provided entity information",
        "primary_entity": "entity_name",
        "supporting_entities": [],
        "question_type": "factual|contextual|mechanism",
        "rationale": "Brief note on why this Q&A adds value (1 sentence)"
    }
]

IMPORTANT:
- Return only the JSON array, no additional text
- Ensure valid JSON formatting
- Each question-answer pair must include all fields
- Keep supporting_entities as an empty list
- If explanation hints at dependencies not provided, state: "Not specified in provided content"
- Every fact must be traceable to the single entity explanation"""
    
        entity_name = entity_data['entity_name']
        entity_explanation = entity_data['entity_explanation']
        
        user_prompt = f"""SINGLE ENTITY INFORMATION:

Entity Name: {entity_name}

Entity Explanation:
{entity_explanation}

YOUR TASK:
Generate comprehensive question-answer pairs that thoroughly cover this entity's information using ONLY the information provided above.

Ensure questions vary in scope—from specific details to broader contextual understanding.

Let the information density guide how many questions to generate. Rich content may warrant multiple questions, while sparse content may only support one focused question.

GROUNDING REMINDER:
- Use ONLY information from this entity explanation
- If relationships to other concepts are mentioned, acknowledge them but don't elaborate beyond what's stated
- Preserve all numbers exactly as given
- If the explanation is sparse, don't pad answers with external knowledge

REMEMBER:
- Keep supporting_entities as an empty list
- Do not reference information from other entities
- Stay strictly within the boundaries of the provided explanation"""
        
        return system_prompt, user_prompt