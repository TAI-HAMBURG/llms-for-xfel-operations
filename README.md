# Issue Detection and Categorization in Operator-Authored Technical Logbooks

This repository contains the code used in the paper:

**Issue Detection and Category Classification in Domain-Specific Technical Logbooks**  
Afshin Karimi, Ingmar Hartl, Henrik Tünnermann, Anne Lauscher  
LREC 2026

The project benchmarks Large Language Models (LLMs) for analyzing operator-authored technical documentation from large-scale scientific infrastructure.

The repository includes:

- data preprocessing scripts
- prompting and evaluation pipelines
- baseline models
- analysis and visualization scripts

---

# Datasets

The datasets introduced in the paper are publicly available via DESY's publication database.

### Logbook Dataset (Binary Issue Detection)

Operator-authored logbook entries labeled for **issue detection**.

- Task: Binary classification (Issue / Non-issue)
- Size: 2,979 entries
- Source: Laser system operation logbooks

Dataset link:

https://bib-pubdb1.desy.de/record/638807

---

### Operator Ticket Dataset (Multi-class Issue Categorization)

Operator-created incident tickets labeled with **13 subsystem categories**.

- Task: Multi-class classification
- Size: 758 tickets
- Categories: 13 normalized technical subsystems

Dataset link:

https://bib-pubdb1.desy.de/record/638651



