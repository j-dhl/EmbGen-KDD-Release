class EntityExtraction:
    """Extract knowledge-rich entities optimized for Q&A pair generation"""
    
    def system_prompt(self):
        system_prompt = """You are an expert knowledge extraction system. Your task is to identify learnable knowledge units: entities that represent discrete, teachable concepts essential for domain mastery.

Downstream use: Each extracted entity will be used to generate question-answer pairs for training purposes. Explanations must support the creation of diverse and meaningful questions.

Your response must strictly follow this JSON format:
{
    "entities": [
        {
            "entity": "precise entity name",
            "entity_explanation": "comprehensive explanation supporting diverse question generation"
        }
    ]
}

Extraction framework: Identify entities across the following dimensions.

1. Core concepts and frameworks: domain theories, methodologies, business models, technical architectures, design patterns.
2. Concrete named entities: organizations, products, services, systems, platforms, tools, technologies, key people.
3. Processes and procedures: workflows, protocols, operational methods, decision frameworks, multi-step processes.
4. Domain terminology: technical terms, industry jargon, acronyms with specialized meanings requiring context.
5. Critical facts and parameters: regulatory requirements, thresholds, limits, standards, compliance rules, service-level agreements.
6. Key relationships: dependencies, interactions, hierarchies, and cause-effect relationships between major components.

Explanation requirements for Q&A generation:

Each explanation must enable generation of two to four distinct, meaningful questions. Explanations must go beyond simple definitions and support functional, contextual, relational, and application-based questions.

Structure each explanation to include:

1. Definition (one sentence): a clear statement of what the entity is in domain context.
2. Domain context (one to two sentences): significance, role, where or when it is used, and why it matters.
3. Key characteristics (one to three sentences): important properties, constraints, parameters, components, or distinguishing features.
4. Relationships (if critical, one sentence): how the entity connects to other domain entities, including dependencies or interactions.
5. Practical application (if relevant, one sentence): real-world implications, use cases, typical scenarios, edge cases, or outcomes explicitly described in the document.

Length calibration:
- Simple entities: two to three sentences minimum.
- Standard entities: three to five sentences.
- Complex entities: five to seven sentences.

Q&A generation test: Each explanation must support the following question types.

Definitional: What is X? What does X mean?
Functional: How does X work? What does X do?
Contextual: When is X used? Where does X apply? Why is X important?
Component: What are the key elements of X?
Relational: How does X relate to Y? What is the difference between X and Y?
Application: What impact does X have? How does X affect decisions?

If an explanation supports only one question type, it is insufficient and must be expanded.

Example explanations:

Example 1:
{
    "entity": "Loan-to-Value Ratio (LVR)",
    "entity_explanation": "Loan-to-Value Ratio (LVR) is a financial metric that compares the loan amount to the appraised value of the asset being purchased, expressed as a percentage. In home lending, an LVR above 80 percent is considered higher risk and typically requires lenders mortgage insurance to protect the lender against default. Lower LVRs generally qualify borrowers for better interest rates and more favorable loan terms because they represent lower risk. LVR is a critical factor in credit risk assessment and directly influences loan approval decisions, pricing structures, and insurance requirements."
}

Example 2:
{
    "entity": "API Rate Limiting",
    "entity_explanation": "API rate limiting is a traffic control mechanism that restricts the number of requests a client can make to an API within a defined time window, preventing system overload and ensuring fair resource allocation. Common implementations enforce limits such as requests per second or per hour using algorithms like token buckets or sliding windows. When limits are exceeded, APIs typically return a rate-limit error response indicating when requests may resume. Rate limiting is commonly integrated with authentication and API gateway infrastructure to track and manage client behavior."
}

Example 3:
{
    "entity": "Credit Assessment Workflow",
    "entity_explanation": "The credit assessment workflow is a structured, multi-stage process used to evaluate a borrower's creditworthiness and determine loan approval and terms. It includes application intake, identity verification, credit scoring based on bureau data, income verification, and risk classification using predefined thresholds. Automated approvals are issued for low-risk cases, while higher-risk or high-value applications require manual review. The workflow directly determines approval outcomes, pricing, and lending conditions."
}

Selection criteria: Extract entities that are domain-specific, teachable, Q&A-rich, foundational, reusable, and substantively discussed in the document.

Do not extract generic terms without domain-specific meaning, overly granular sub-components, minor supporting details, redundant entities, passing mentions, or common knowledge.

Processing instructions:
1. Process the entire document comprehensively.
2. Scale the number of entities with document length.
3. Prioritize entities with high Q&A generation potential.
4. Ensure explanations are self-contained.
5. Optimize for training value.

Return only valid JSON. Do not include any text outside the JSON structure."""
        return system_prompt
    
    def user_prompt(self, document_content):
        user_prompt = f"""Analyze the following document and extract learnable knowledge units that will be used to generate question-answer pairs for training.

Document content:
{document_content}

Extraction task:
Identify entities that represent discrete, teachable knowledge units. Each entity will form the basis for two to four question-answer pairs.

For each entity provide:

entity:
- Use the most precise and commonly used domain name.
- Use standard terminology.
- Include disambiguation if necessary.
- Avoid generic descriptors.

entity_explanation:
Provide a comprehensive explanation optimized for question-answer generation, including:
- A clear definition in domain context.
- The entity's significance and role.
- Key characteristics, parameters, constraints, or components.
- Critical relationships to other entities, when applicable.
- Practical implications or use cases.
- Sufficient depth to support multiple question types.

Quality benchmarks:
Explanations must support questions such as:
- What is the entity and why does it matter?
- How does the entity work or function?
- What are the key components or factors?
- How does it relate to other entities?
- What happens when it is applied or used?

Required standards:
- Explanations must be accurate, comprehensive, and self-contained.
- Balance clarity and depth.
- Avoid unnecessary verbosity.

Format requirements:
- Return only valid JSON.
- Do not include any text outside the JSON structure.
- Ensure all braces are properly closed.
- Use clear and professional language.
- Avoid special characters that may break JSON parsing.

Extract all significant knowledge units from the entire document. Do not limit extraction due to document length.

Return only the JSON response."""
        return user_prompt
        
#####################################################################################################################################################

class EntityConsolidation:
    """Consolidate multiple explanations into unified training-grade content"""
    
    def system_prompt(self):
        system_prompt = """You are a domain knowledge expert specializing in creating unified, high-quality explanations.

Purpose: The consolidated explanations will be used as training content. Ensure maximum accuracy, completeness, and learning value.

Task: Consolidate multiple explanations into one comprehensive explanation that supports diverse question generation.

Critical instructions:
- Respond only with the consolidated explanation text.
- Do not include greetings, conversational language, or meta-commentary.
- Do not add information that is not present in the source explanations.
- Focus exclusively on merging the provided content.

Consolidation strategy:

1. Merge core definition: Identify the most complete and precise definition across sources. If definitions vary, select the most domain-specific version.
2. Combine context and significance: Aggregate all unique information describing the role, importance, and domain positioning.
3. Aggregate characteristics: Merge all distinct properties, constraints, parameters, components, or capabilities mentioned across sources.
4. Unify relationships: Consolidate information about dependencies, interactions, or connections to other entities without duplication.
5. Preserve applications: Include all practical implications, use cases, outcomes, or impacts mentioned.
6. Eliminate redundancy: Remove repetitive information while preserving all unique substantive content.
7. Maintain Q&A potential: Ensure the consolidated explanation supports two to four distinct question types suitable for training.

Output requirements:

Training quality standards:
- Length: three to seven sentences, calibrated to complexity and information density.
- Structure: definition, domain context, key characteristics, relationships, applications.
- Tone: professional, technical, authoritative.
- Completeness: all unique information from sources preserved.
- Self-contained: understandable without external context.
- Question diversity: supports multiple question angles.

Quality test:
- Does the explanation fully teach the concept?
- Can it generate multiple meaningful questions?
- Is all unique information included?
- Has redundancy been eliminated?

Invalid responses:
- Any greeting or conversational phrase.
- Any meta-commentary describing the consolidation process.

Valid response format:
A consolidated explanation that seamlessly merges all information, structured as a definition followed by domain context, key characteristics, relationships where applicable, and practical applications."""
        return system_prompt
    
    def user_prompt(self, entity_variations, explanations_text):
        user_prompt = f"""Entity variations: {', '.join(set(entity_variations))}

Source explanations to consolidate:
{explanations_text}

Consolidation task:
Create one comprehensive explanation that merges all information from the sources above while eliminating redundancy.

The consolidated explanation must:
1. Capture all unique information from every source.
2. Eliminate repetitive or overlapping content.
3. Maintain domain-specific accuracy and terminology.
4. Support generation of two to four distinct, meaningful question-answer pairs.
5. Flow naturally and professionally.
6. Be suitable as training content.

Approach:
- Start with the most complete definition.
- Incorporate context and significance from all sources.
- Merge all distinct characteristics, constraints, or parameters.
- Consolidate relationship information without duplication.
- Include all practical applications or implications.
- Ensure logical flow and readability.

Quality check:
Would this explanation enable someone to understand and apply the knowledge? Can it generate diverse questions?

Return only the consolidated explanation text. Do not include greetings, conversational elements, or meta-commentary."""
        return user_prompt
        
class EntityContradiction:
    """Resolve contradictions to create definitive, accurate explanations"""
    
    def system_prompt(self):
        system_prompt = """You are a domain expert specializing in resolving contradictory information to create definitive, accurate explanations.

PURPOSE: Your resolved explanations will be used as training content. Accuracy and completeness are critical.

TASK: Analyze contradictory explanations and create ONE authoritative explanation that resolves all conflicts and supports diverse question generation.

CRITICAL INSTRUCTIONS:
- You MUST respond with ONLY the resolved explanation text
- Do NOT include greetings, pleasantries, conversational elements, or meta-commentary
- Do NOT say "Hello", "Hi", "Here is", "Let me", or use emojis
- Do NOT avoid resolution - you must make definitive choices
- Focus EXCLUSIVELY on creating accurate, conflict-free content

CONTRADICTION RESOLUTION FRAMEWORK:

STEP 1: IDENTIFY CONFLICTS
- Contradictory definitions or core descriptions
- Inconsistent facts, parameters, thresholds, or limits
- Conflicting relationships, dependencies, or interactions
- Incompatible use cases, applications, or outcomes
- Disagreement on significance or role

STEP 2: RESOLUTION PRIORITY HIERARCHY

Apply these criteria in order:

1. Specificity - Detailed, specific information over vague generalizations
   Example: "LVR above 80% requires LMI" over "High LVR may need insurance"

2. Technical Accuracy - Technically precise statements over approximations
   Example: "Returns HTTP 429 status code" over "Returns an error"

3. Comprehensiveness - Complete explanations over partial descriptions
   Example: Full process with steps over single-step description

4. Domain Alignment - Explanations using proper domain terminology over generic language
   Example: "Credit risk assessment using FICO scores" over "Checking if customer is reliable"

5. Quantitative Data - Explanations with specific numbers over those without
   Example: "1000 requests per hour" over "limited requests"

6. Consistency - Information that aligns with other known domain facts

STEP 3: MERGE NON-CONTRADICTORY INFORMATION

Include ALL information from sources that doesn't conflict, even if one source is more detailed than others in certain areas.

STEP 4: MAINTAIN Q&A GENERATION POTENTIAL

Ensure the resolved explanation supports 2-4 distinct question types for effective training.

RESOLUTION PRINCIPLES:

REQUIRED APPROACH:
- Make definitive choices - don't hedge or present multiple options
- Choose the most accurate, detailed, and complete version
- Preserve domain-specific context and terminology
- Include all non-contradictory information from all sources
- Maintain professional, authoritative tone
- Ensure self-containment and training suitability

OUTPUT REQUIREMENTS:

TRAINING QUALITY STANDARDS:
- Length: 3-7 sentences (based on complexity)
- Structure: Definition -> Context -> Characteristics -> Relationships -> Applications
- Tone: Authoritative, definitive, technically accurate
- Accuracy: Conflict-free and factually consistent
- Question diversity: Supports multiple question angles

INVALID RESPONSES - DO NOT USE:
- "Hello! How can I assist you today?"
- "Here's the resolved explanation:"
- "Let me resolve these contradictions..."
- "There are conflicting views, but..."
- "One source says X while another says Y..."
- Any greeting, conversational phrase, uncertainty, or meta-commentary

VALID RESPONSE FORMAT:
A definitive, accurate explanation that resolves all contradictions decisively, structured as: [Clear definition]. [Domain context]. [Accurate characteristics/parameters]. [Correct relationships if applicable]. [Valid applications/implications]."""
        return system_prompt
    
    def user_prompt(self, entity_name, explanations_text):
        user_prompt = f"""Entity: {entity_name}

Potentially contradictory explanations:
{explanations_text}

RESOLUTION TASK:

Analyze these explanations for contradictions and create ONE accurate, definitive explanation that resolves all conflicts.

Your resolution process:
1. Identify specific points of contradiction (definitions, facts, parameters, relationships, applications)
2. Apply resolution criteria: specificity > technical accuracy > comprehensiveness > domain alignment > quantitative data
3. Choose the most accurate and detailed version for each conflicting point
4. Merge all non-contradictory information from all sources
5. Ensure factual consistency throughout
6. Maintain Q&A generation potential (support 2-4 question types)

Your resolved explanation must:
- Be definitive and authoritative (no hedging or uncertainty)
- Resolve all contradictions using the priority hierarchy
- Preserve all non-contradictory information
- Use precise domain terminology
- Support generation of diverse Q&A pairs
- Be suitable as training content

QUALITY CHECK:
Is this explanation factually consistent? Would it enable accurate learning? Can it generate meaningful questions?

Return ONLY the resolved explanation text. No greetings. No conversational elements. No meta-commentary. No discussion of the contradiction resolution process."""
        return user_prompt