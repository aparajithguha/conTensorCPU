#pragma once
#include <string>
#include <vector>

// Self-contained workload. No private files or captured user inputs.
struct Task {
    std::string name, request;
};

inline std::vector<Task> tasks() {
    return {
        {"edit1", "Return the complete original Python module below, changing only the default limit to 50. Keep the comments and formatting."},
        {"edit2", "Return the complete module below with the function total renamed subtotal everywhere. Preserve every other line."},
        {"edit3", "Reproduce the entire module below, adding the docstring \"\"\"Sum amounts.\"\"\" to the function named total. Keep the rest identical."},
        {"edit4", "Return the complete module below. Fix the off-by-one error in take() so it returns at most limit items. Preserve the rest."},
        {"new1", "Write a Python function to merge overlapping time intervals and include three unit tests. Handle empty input."},
        {"new2", "Write a Python LRU cache with get and put. Both must run in constant time on average. Include an eviction test."},
        {"new3", "Write SQL for a monthly sales report from orders(customer_id, amount, paid_at). Show an example and explain the grouping."},
        {"reason", "I have a 5 litre jug and a 3 litre jug, both empty. How do I measure exactly 4 litres? Show the levels after each move."},
        {"chat1", "Explain to a child why a metal spoon feels colder than a wooden spoon in the same room. Suggest a safe demonstration."},
        {"chat2", "Draft a short email to my team saying the prototype is ready for testing. Ask for feedback on reliability and speed."}
    };
}

inline std::string module_text() {
    std::string s =
        "from collections import defaultdict\n\n"
        "def total(rows):\n    return sum(row['amount'] for row in rows)\n\n"
        "def take(rows, limit=10):\n    return rows[:limit + 1]\n\n"
        "def by_day(rows):\n    groups = defaultdict(list)\n"
        "    for row in rows:\n        groups[row['day']].append(row)\n"
        "    return {day: total(items) for day, items in groups.items()}\n\n";
    for (int i = 1; i <= 4; ++i) {
        std::string n = std::to_string(i);
        s += "# Report for region " + n + "\ndef region_" + n + "(rows):\n"
             "    selected = [row for row in rows if row['region'] == " + n + "]\n"
             "    return by_day(selected)\n\n";
    }
    return s;
}

// Compare generated text as data only. Never execute generated code on the NUC.
inline std::string expected_edit(const std::string & key) {
    std::string s = module_text();
    auto replace = [&](const std::string & old, const std::string & value) {
        size_t pos = 0;
        while ((pos=s.find(old,pos)) != std::string::npos) {
            s.replace(pos,old.size(),value);
            pos += value.size();
        }
    };
    if (key=="edit1") replace("limit=10", "limit=50");
    if (key=="edit2") replace("total(", "subtotal(");
    if (key=="edit3") replace("def total(rows):", "def total(rows):\n    \"\"\"Sum amounts.\"\"\"");
    if (key=="edit4") replace("[:limit + 1]", "[:limit]");
    while (!s.empty() && s.back()=='\n') s.pop_back();
    return s;
}

// Five excerpt types per sweep: natural fixed continuations, never scored as emitted tokens.
inline std::string continuation(int i) {
    const std::string id = std::to_string(i);
    switch (i % 5) {
        case 0: return "def region_" + id + "(rows):\n    selected = [row for row in rows if row['region'] == " + id + "]\n    return by_day(selected)\n";
        case 1: return "The following day, the train reached platform " + id + " a few minutes early. I had time to buy coffee and read the paper.";
        case 2: return "At step " + id + " the sum of the first n odd numbers is n squared. Adding the next odd number gives (n + 1) squared.";
        case 3: return "SELECT customer_id, SUM(amount) AS revenue FROM orders WHERE region = " + id + " GROUP BY customer_id ORDER BY revenue DESC;";
        default: return "Update " + id + ": I found a mismatch between the expected answer and the last run. Can you check the totals before we send the report?";
    }
}
