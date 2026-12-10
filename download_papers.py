"""
download_papers.py
==================
Automatically downloads research papers and competitive exam papers
directly into your private_library/ folder.

The server's watcher will auto-detect and index them within 5 seconds.

Usage:
    cd ~/Desktop/Major_project
    source venv/bin/activate
    python download_papers.py
"""
import os
import time
import urllib.request
import urllib.error

PRIVATE_LIBRARY = "./private_library"
os.makedirs(PRIVATE_LIBRARY, exist_ok=True)

# ── Paper list ────────────────────────────────────────────────────────────────
# Format: (filename, url, category)
PAPERS = [

    # ── ML / AI Foundational Papers ──────────────────────────────────────────
    (
        "attention_is_all_you_need.pdf",
        "https://arxiv.org/pdf/1706.03762",
        "ML/AI"
    ),
    (
        "bert_pretraining_transformers.pdf",
        "https://arxiv.org/pdf/1810.04805",
        "NLP"
    ),
    (
        "gpt3_language_models.pdf",
        "https://arxiv.org/pdf/2005.14165",
        "ML/AI"
    ),
    (
        "llama_open_efficient_foundation.pdf",
        "https://arxiv.org/pdf/2302.13971",
        "ML/AI"
    ),
    (
        "reinforcement_learning_from_human_feedback.pdf",
        "https://arxiv.org/pdf/2203.02155",
        "ML/AI"
    ),
    (
        "chain_of_thought_prompting.pdf",
        "https://arxiv.org/pdf/2201.11903",
        "ML/AI"
    ),

    # ── Computer Vision Papers ────────────────────────────────────────────────
    (
        "resnet_deep_residual_learning.pdf",
        "https://arxiv.org/pdf/1512.03385",
        "Computer Vision"
    ),
    (
        "yolo_real_time_object_detection.pdf",
        "https://arxiv.org/pdf/1506.02640",
        "Computer Vision"
    ),
    (
        "vit_image_worth_16x16_words.pdf",
        "https://arxiv.org/pdf/2010.11929",
        "Computer Vision"
    ),
    (
        "gan_generative_adversarial_nets.pdf",
        "https://arxiv.org/pdf/1406.2661",
        "Computer Vision"
    ),
    (
        "diffusion_models_beat_gans.pdf",
        "https://arxiv.org/pdf/2105.05233",
        "Computer Vision"
    ),
    (
        "clip_learning_transferable_visual.pdf",
        "https://arxiv.org/pdf/2103.00020",
        "Computer Vision"
    ),

    # ── NLP Papers ────────────────────────────────────────────────────────────
    (
        "word2vec_efficient_estimation.pdf",
        "https://arxiv.org/pdf/1301.3781",
        "NLP"
    ),
    (
        "roberta_robustly_optimized_bert.pdf",
        "https://arxiv.org/pdf/1907.11692",
        "NLP"
    ),
    (
        "t5_exploring_transfer_learning.pdf",
        "https://arxiv.org/pdf/1910.10683",
        "NLP"
    ),
    (
        "xlnet_generalized_autoregressive.pdf",
        "https://arxiv.org/pdf/1906.08237",
        "NLP"
    ),

    # ── Systems / OS Papers ───────────────────────────────────────────────────
    (
        "mapreduce_simplified_data_processing.pdf",
        "https://static.googleusercontent.com/media/research.google.com/en//archive/mapreduce-osdi04.pdf",
        "Systems"
    ),
    (
        "bigtable_distributed_storage.pdf",
        "https://static.googleusercontent.com/media/research.google.com/en//archive/bigtable-osdi06.pdf",
        "Systems"
    ),
    (
        "dynamo_amazons_highly_available.pdf",
        "https://www.allthingsdistributed.com/files/amazon-dynamo-sosp2007.pdf",
        "Systems"
    ),
    (
        "raft_consensus_algorithm.pdf",
        "https://raft.github.io/raft.pdf",
        "Systems"
    ),
    (
        "spanner_google_globally_distributed.pdf",
        "https://static.googleusercontent.com/media/research.google.com/en//archive/spanner-osdi2012.pdf",
        "Systems"
    ),

    # ── Security Papers ───────────────────────────────────────────────────────
    (
        "adversarial_examples_machine_learning.pdf",
        "https://arxiv.org/pdf/1312.6199",
        "Security"
    ),
    (
        "towards_deep_learning_models_resistant.pdf",
        "https://arxiv.org/pdf/1706.06083",
        "Security"
    ),

    # ── Reinforcement Learning ────────────────────────────────────────────────
    (
        "dqn_playing_atari_deep_reinforcement.pdf",
        "https://arxiv.org/pdf/1312.5602",
        "ML/AI"
    ),
    (
        "alphago_mastering_game_go.pdf",
        "https://www.nature.com/articles/nature16961.pdf",
        "ML/AI"
    ),

]

# ── Company Placement Paper metadata ─────────────────────────────────────────
# These are seeded as metadata entries since placement papers
# are not freely available as PDFs — we create rich text files
# that your system can index and chat with.

PLACEMENT_CONTENT = [
    {
        "filename": "tcs_nqt_preparation_guide.txt",
        "title": "TCS NQT — Complete Preparation Guide",
        "content": """TCS National Qualifier Test (NQT) Preparation Guide

EXAM PATTERN:
- Numerical Ability: 26 questions, 40 minutes
- Verbal Ability: 24 questions, 30 minutes  
- Reasoning Ability: 30 questions, 50 minutes
- Programming Logic: 10 questions, 15 minutes
- Coding: 2 questions, 45 minutes (C, C++, Java, Python)

NUMERICAL ABILITY TOPICS:
1. Number Systems: LCM, HCF, Divisibility rules, Remainders
2. Arithmetic: Percentages, Profit/Loss, Simple & Compound Interest
3. Algebra: Linear equations, Quadratic equations, Progressions (AP, GP)
4. Geometry: Areas, Volumes, Triangles, Circles
5. Data Interpretation: Tables, Bar graphs, Pie charts, Line graphs
6. Permutations & Combinations, Probability

VERBAL ABILITY TOPICS:
1. Reading Comprehension (2-3 passages)
2. Sentence Completion and Error Detection
3. Synonyms, Antonyms, Analogies
4. Para Jumbles and Para Completion
5. Critical Reasoning

REASONING ABILITY TOPICS:
1. Logical Reasoning: Blood Relations, Directions, Seating Arrangements
2. Syllogisms and Statements/Conclusions
3. Series Completion (Number, Letter, Figure)
4. Coding-Decoding
5. Data Sufficiency
6. Puzzles and Grid-based problems

PROGRAMMING LOGIC TOPICS:
1. Pseudocode interpretation
2. Flowchart analysis
3. Output prediction for code snippets
4. Time and Space complexity basics
5. Recursion and iteration concepts

CODING SECTION:
- Easy to Medium difficulty
- Languages: C, C++, Java, Python
- Topics: Arrays, Strings, Basic Math, Sorting, Searching
- Focus on: Pattern printing, Prime numbers, Fibonacci, Palindrome, Anagram

PREPARATION TIPS:
1. Practice 30 minutes of aptitude daily
2. Focus on speed and accuracy
3. Learn shortcuts for calculations
4. Practice coding problems on HackerRank, LeetCode
5. Take mock tests regularly
6. Time management is crucial

IMPORTANT FORMULAS:
- Simple Interest = PNR/100
- Compound Interest = P(1+R/100)^N - P
- Distance = Speed × Time
- Work = Rate × Time
- Probability = Favorable/Total outcomes
"""
    },
    {
        "filename": "amazon_sde_interview_guide.txt",
        "title": "Amazon SDE Interview — Complete Guide",
        "content": """Amazon Software Development Engineer Interview Guide

INTERVIEW ROUNDS:
1. Online Assessment (OA): 2 coding problems + work simulation
2. Phone Screen: 1 coding + behavioral
3. Virtual Onsite (4-5 rounds):
   - 2-3 Coding rounds
   - System Design round (SDE-2 and above)
   - Behavioral/Leadership Principles round

AMAZON LEADERSHIP PRINCIPLES (Most Important):
1. Customer Obsession — Start with customer, work backwards
2. Ownership — Act on behalf of the entire company
3. Invent and Simplify — Expect and require innovation
4. Are Right, A Lot — Strong judgment and good instincts
5. Learn and Be Curious — Never stop learning
6. Hire and Develop the Best — Raise the performance bar
7. Insist on the Highest Standards — Raise standards continually
8. Think Big — Create and communicate a bold direction
9. Bias for Action — Speed matters in business
10. Frugality — Accomplish more with less
11. Earn Trust — Listen attentively, speak candidly
12. Dive Deep — Stay connected to details
13. Have Backbone; Disagree and Commit
14. Deliver Results — Focus on key inputs, deliver on time

CODING TOPICS (By Frequency):
HIGH PRIORITY:
- Arrays and Strings (Two pointers, Sliding window)
- Dynamic Programming (Knapsack, LCS, Edit distance)
- Trees (Binary trees, BST, Traversals)
- Graphs (BFS, DFS, Shortest path, Topological sort)
- Hash Maps and Sets

MEDIUM PRIORITY:
- Linked Lists (Reversal, Cycle detection, Merge)
- Heaps and Priority Queues
- Binary Search and variants
- Stack and Queue problems
- Recursion and Backtracking

SYSTEM DESIGN TOPICS:
- URL Shortener (like bit.ly)
- Design Amazon's recommendation system
- Design a distributed file storage system (like S3)
- Design a real-time leaderboard
- Design a notification system
- Concepts: CAP theorem, Consistent hashing, Load balancing

BEHAVIORAL QUESTIONS (STAR format):
- Tell me about a time you failed
- Describe a time you had a conflict with a teammate
- Tell me about your most challenging project
- Describe a time you went above and beyond for a customer
- Tell me about a time you made a data-driven decision

PREPARATION STRATEGY:
1. LeetCode: Focus on Medium problems, do 150+ problems
2. Behavioral: Prepare 2-3 stories per Leadership Principle
3. System Design: Study "Designing Data-Intensive Applications"
4. Mock Interviews: Practice with peers or on Pramp
"""
    },
    {
        "filename": "infosys_placement_guide.txt",
        "title": "Infosys InfyTQ & Placement — Complete Guide",
        "content": """Infosys Placement Process Guide

SELECTION PROCESS:
1. InfyTQ Certification (Preferred) OR
2. Off-Campus/On-Campus Drive:
   - Aptitude Test (Rounds 1 & 2)
   - Coding Round
   - Technical Interview
   - HR Interview

APTITUDE TEST — ROUND 1 (Puzzle Solving):
- 5 puzzles in 35 minutes
- Focus: Logical reasoning, pattern recognition
- Types: Number puzzles, Matchstick problems, Visual reasoning
- Tips: Practice brain teasers, Sudoku-type problems

APTITUDE TEST — ROUND 2 (Math & Logical):
- 10 questions, 35 minutes
- Topics: Algebra, Geometry, Statistics, Logical deduction
- Difficulty: Medium to Hard

CODING ROUND:
- 2 coding problems
- Languages: C, C++, Java, Python
- Time: 3 hours total
- Difficulty: Easy to Medium
- Focus areas:
  * String manipulation
  * Array operations
  * Basic sorting and searching
  * Mathematical problems

TECHNICAL INTERVIEW TOPICS:
1. Programming: OOPs concepts, Java/Python/C++ fundamentals
2. Data Structures: Arrays, Linked Lists, Trees, Graphs
3. Algorithms: Sorting, Searching, Dynamic Programming
4. DBMS: SQL queries, Normalization, Transactions
5. OS: Process management, Memory management, Deadlocks
6. Networking: OSI model, TCP/IP, HTTP/HTTPS
7. Projects: Deep knowledge of your final year project

HR INTERVIEW:
- Tell me about yourself
- Why Infosys?
- Where do you see yourself in 5 years?
- Strengths and weaknesses
- Situational questions

INFYTQ CERTIFICATION:
- Foundation level: Python basics, OOPs, Data Structures
- Specialist level: Advanced Python, Algorithms
- Score > 65% for specialist, > 55% for foundation
- Valid for 1 year

KEY PREPARATION TIPS:
1. Master at least one programming language completely
2. Practice SQL queries (JOINs, subqueries, aggregations)
3. Understand OOPs principles with real examples
4. Know your resume projects inside out
5. Be confident and clear in communication
"""
    },
    {
        "filename": "wipro_elite_placement_guide.txt",
        "title": "Wipro ELITE & National Talent Hunt — Guide",
        "content": """Wipro ELITE and National Talent Hunt (NTH) Preparation Guide

WIPRO ELITE SELECTION PROCESS:
1. Online Test (AMCAT-based):
   - Quantitative Aptitude: 16 questions, 16 minutes
   - English: 22 questions, 18 minutes
   - Logical Reasoning: 14 questions, 14 minutes
   - Written Communication Test: 1 essay, 20 minutes
2. Technical Test: 60 minutes coding + MCQs
3. Technical Interview
4. HR Interview

QUANTITATIVE APTITUDE TOPICS:
- Number Systems and Series
- Percentage, Profit & Loss
- Time, Speed, Distance
- Time and Work
- Permutations, Combinations, Probability
- Data Interpretation

LOGICAL REASONING TOPICS:
- Verbal Reasoning: Analogies, Classification, Series
- Non-Verbal: Pattern completion, Mirror images
- Critical Reasoning: Arguments, Assumptions
- Logical Deduction: Syllogisms

TECHNICAL TEST:
Coding (45 minutes, 2 problems):
- Arrays, Strings, Patterns
- Basic algorithms
- Mathematical computations

MCQ (15 minutes, 20 questions):
- C/C++/Java basics
- Data Structures
- Operating Systems basics
- DBMS fundamentals

TECHNICAL INTERVIEW TOPICS:
1. Programming fundamentals (C, C++, or Java)
2. OOPs: Inheritance, Polymorphism, Encapsulation, Abstraction
3. Data Structures: Implementation and complexity
4. Algorithms: Sorting algorithms, their time complexities
5. DBMS: Normalization, SQL queries
6. OS: Scheduling algorithms, Memory management
7. Computer Networks: Protocols, OSI layers
8. Your academic projects

HR INTERVIEW:
- Why do you want to join Wipro?
- What are your career goals?
- Are you flexible for relocation?
- Team vs individual work preference
- Handling pressure and deadlines

IMPORTANT TOPICS FOR ALL COMPANY EXAMS:
Data Structures Time Complexities:
- Array access: O(1), search: O(n)
- Linked List insert: O(1), search: O(n)
- Binary Search Tree search: O(log n) average
- Hash Table: O(1) average for all operations
- Heap insert/delete: O(log n)

Sorting Algorithms:
- Bubble Sort: O(n²) — stable
- Selection Sort: O(n²) — not stable
- Insertion Sort: O(n²) — stable, good for small arrays
- Merge Sort: O(n log n) — stable
- Quick Sort: O(n log n) average — not stable
- Heap Sort: O(n log n) — not stable
"""
    },
    {
        "filename": "gate_cs_syllabus_guide.txt",
        "title": "GATE CS — Complete Syllabus and Preparation Guide",
        "content": """GATE Computer Science (CS) Complete Guide

EXAM PATTERN:
- Total Questions: 65
- Total Marks: 100
- Duration: 3 hours
- General Aptitude: 10 questions, 15 marks
- Technical: 55 questions, 85 marks
- Negative Marking: 1/3 for MCQs, no penalty for NAT

SECTION-WISE SYLLABUS AND WEIGHTAGE:

1. DISCRETE MATHEMATICS (8-10 marks):
- Propositional and first-order logic
- Sets, relations, functions
- Partial orders and lattices
- Graphs: connectivity, matching, coloring
- Combinatorics: counting, recurrences, generating functions

2. LINEAR ALGEBRA (4-6 marks):
- Matrices, determinants, eigenvalues
- LU decomposition
- Systems of linear equations

3. CALCULUS (3-5 marks):
- Limits, continuity, differentiability
- Mean value theorems
- Definite integrals
- Maxima and minima

4. PROBABILITY & STATISTICS (4-6 marks):
- Random variables, distributions
- Mean, median, mode, standard deviation
- Conditional probability, Bayes theorem
- Binomial, Poisson, Normal distributions

5. DATA STRUCTURES & ALGORITHMS (12-15 marks):
- Arrays, stacks, queues, linked lists
- Trees: BST, AVL, Red-Black, B-trees
- Heaps and priority queues
- Graphs: BFS, DFS, shortest paths, MST
- Hashing
- Sorting: all algorithms and complexities
- Dynamic programming
- Divide and conquer

6. THEORY OF COMPUTATION (8-10 marks):
- Regular languages, DFA, NFA, regex
- Context-free languages, PDA, CFG
- Turing machines, decidability
- Complexity classes P, NP, NP-complete

7. COMPILER DESIGN (5-7 marks):
- Lexical analysis, parsing (LL, LR)
- Syntax-directed translation
- Intermediate code generation
- Code optimization

8. OPERATING SYSTEMS (8-10 marks):
- Processes, threads, scheduling
- Memory management: paging, segmentation
- Virtual memory, page replacement
- File systems
- Deadlocks: detection, prevention, avoidance
- Synchronization: semaphores, monitors

9. DATABASE MANAGEMENT (8-10 marks):
- ER model, relational model
- SQL (queries, joins, subqueries)
- Normalization (1NF to BCNF)
- Transactions, ACID properties
- Concurrency control, recovery

10. COMPUTER NETWORKS (8-10 marks):
- OSI and TCP/IP models
- Data link: error detection, MAC protocols
- Network layer: IP addressing, routing
- Transport layer: TCP, UDP
- Application layer: HTTP, DNS, FTP

11. COMPUTER ORGANIZATION (5-7 marks):
- Boolean algebra and logic gates
- Combinational circuits
- Sequential circuits: flip-flops, registers
- Memory: cache, RAM types
- I/O organization, interrupts
- Pipelining

PREPARATION STRATEGY:
Year 1 (Foundation): Cover all topics, practice NPTEL lectures
Year 2 (Practice): Previous year papers, mock tests
Last 3 months: Revision, full-length mocks, weak area focus

RECOMMENDED RESOURCES:
- NPTEL Video Lectures (IIT professors)
- Previous 15 years GATE papers
- GeeksforGeeks GATE corner
- GateOverflow for solutions
- Made Easy or ACE Academy study material
"""
    },
]


def download_pdf(filename, url, category):
    """Download a PDF from URL into private_library/."""
    dest = os.path.join(PRIVATE_LIBRARY, filename)

    if os.path.exists(dest):
        print(f"  ⏭  Already exists: {filename}")
        return True

    try:
        print(f"  ⬇  Downloading: {filename} ...", end="", flush=True)
        headers = {"User-Agent": "Mozilla/5.0 (compatible; ResearchPortal/1.0)"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as response:
            content = response.read()
            if len(content) < 1000:
                print(f" ✗ Too small, may not be a valid PDF")
                return False
            with open(dest, "wb") as f:
                f.write(content)
        size_kb = len(content) // 1024
        print(f" ✅ ({size_kb} KB)")
        return True
    except Exception as e:
        print(f" ✗ Failed: {e}")
        return False


def create_text_file(item):
    """Create a text file for placement content."""
    dest = os.path.join(PRIVATE_LIBRARY, item["filename"])
    if os.path.exists(dest):
        print(f"  ⏭  Already exists: {item['filename']}")
        return True
    with open(dest, "w", encoding="utf-8") as f:
        f.write(item["content"])
    print(f"  ✅ Created: {item['filename']}")
    return True


def main():
    print("\n" + "="*60)
    print("  Research Portal — Paper Downloader")
    print("="*60)
    print(f"\nDownloading to: {os.path.abspath(PRIVATE_LIBRARY)}")
    print("The server will auto-index files as they arrive.\n")

    # ── Research Papers ───────────────────────────────────────────────────────
    categories = {}
    for filename, url, cat in PAPERS:
        if cat not in categories:
            categories[cat] = []
        categories[cat].append((filename, url))

    success = 0
    failed  = 0

    for cat, papers in categories.items():
        print(f"\n📚 {cat} ({len(papers)} papers)")
        for filename, url in papers:
            ok = download_pdf(filename, url, cat)
            if ok: success += 1
            else:  failed  += 1
            time.sleep(0.5)  # be polite to servers

    # ── Placement / Competitive Content ───────────────────────────────────────
    print(f"\n🏢 Company & Exam Preparation Guides ({len(PLACEMENT_CONTENT)} files)")
    for item in PLACEMENT_CONTENT:
        create_text_file(item)
        success += 1

    print("\n" + "="*60)
    print(f"✅ Done! {success} files added, {failed} failed")
    print(f"\nFiles are in: {os.path.abspath(PRIVATE_LIBRARY)}")
    print("If your server is running, papers are being indexed now.")
    print("Refresh your dashboard in ~30 seconds to see them.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()