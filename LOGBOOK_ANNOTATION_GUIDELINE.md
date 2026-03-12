# Logbook Issue Annotation Guidelines

Version: Draft 2

Author: Afshin Karimi  
Project: AI-powered XFEL Laser Operations  
Institution: DESY / TAI  

---

# 1 Introduction

Electronic logbooks (eLogBooks) at DESY https://ttfinfo.desy.de are routinely used to document operational actions, observations, ideas, measurements, system status and notable events such as system failures of important research infrastructure components, such as accelerators and lasers. 
This document provides the guidelines for labeling an eLogBook entry as "issue" e.g. a fault, malfunction, wrong setting or anything which affects laser beam delivery and "non-issue", e.g. other types of entries, such as measurements, information on setup or parameter changes. We hereby focuses on a sub-set of all eLogBooks which are related to **laser systems**.  

For this purpose you will be presented a random set of eLogBook entries where all images are removed. 
You will only given the information entered in the fields
Title
Author
Date / Time
Text

Based on this information it is up to you to decide if this eLogBook entry describes an "issue" or an "non-issue"

The resulting dataset will be used to evaluate large language models for **automatic issue detection in operational logbooks**.

---

# Label Studio

The annotation task will be performed using **Label Studio**:

http://fslallm1.desy.de:8080/

You will need to select the project assigned to you.

On the left side you will see **100 logbook entries**.

When selecting an entry, the following information will be displayed:

- **Date / Time**
- **Authors**
- **Title**
- **Text**

Below the entry you will see two options:

- **Issue**
- **Not Issue**

Select **exactly one label**.

---

# 2 Annotation Task

For each logbook entry, annotators must determine whether the entry reports a **technical issue**.

Annotators must assign one of the following labels:

| Label | Description |
|------|-------------|
| Issue | The entry reports a malfunction, failure, alarm, unexpected system behavior requiring operator intervention, or operator action which is responding to those failures. |
| Not Issue | The entry describes routine operation, informational updates, measurement, system change,  monitoring results, or operator actions which are not related to "issues". |

---

# 3 Definition of an Issue

For the purpose of this annotation task, an **issue** is defined as:

> A malfunction, fault, alarm, failure, or unexpected system behavior that requires operator intervention or indicates degraded system performance.

Typical indicators of issues include:

- something not working or broken
- performance below specification
- unstable output
- lock lost
- alarm or warning triggered
- component failure
- hardware malfunction
- unexpected shutdown
- user complaints about insufficient performance

Entries describing routine operation, schedules, task summaries, measurements,  should not be labeled as issues.

---

# 4 Examples

## Example 1 — Issue

**Date:** 21.06.2023 15:16:05  
**Authors:** [PERSON], [PERSON]  
**Title:** neocon  

**Text:**

neocon

Laser 2 — unable to turn off AMP C

---
update: this could be fixed by power-cycling the neolase box

**Annotation**

Issue Label: **Issue**

---

## Example 2 — Not Issue

**Date:** 11.08.2023 15:01:33  
**Authors:** [PERSON]  
**Title:** microscope image of vacuum window ug 7  

**Text:**

microscope image of vacuum window ug 7

initial inspection

- note to scale: unfortunately was not saved to images this time. Fill image size corresponds to ~2 mm
- vacuum side: relatively clean, only some digs (round features)
- front (outside): many scratches and foggy areas

**Annotation**

Issue Label: **Not Issue**

---

## Example 3 — Issue

**Date:** 11.04.2023 16:45:55  
**Authors:** [PERSON]  
**Title:** YACSO.xml  

**Text:**

Tried a different cable with the old camera but still observed connection problems.  
Replaced the camera on the old cable and communication works again at 1 GBit with 10 fps.

Network interface status check performed.

Made backup of configuration file:

camera_server.conf_2023-04-11_16-48-10_After_BSA_24_FF_Exchange.gz

**Annotation**

Issue Label: **Issue**

Explanation: The entry describes troubleshooting and fixing a hardware/network connection problem.

---

## Example 4 — Issue

**Date:** 31.01.2023 09:47:16  
**Authors:** [PERSON]  
**Title:** [TICKET_ID] restarted picomotor server  

**Text:**

[TICKET_ID] restarted picomotor server

- it stopped due to "queue too long"

**Annotation**

Issue Label: **Issue**

---

## Example 5 — Issue

**Date:** 04.04.2022 12:36:26  
**Authors:** [PERSON], [PERSON]  
**Title:** MBI Laser Locking Fixed  

**Text:**

Checked cables and signals.

Lowered output gain of fast P amplifier from 60 to 40 via potentiometer because the fast PZT actuator was oscillating.

Laser is locked to 1.3 GHz again.

Tested detuning and relocking. Everything appears stable now.

**Annotation**

Issue Label: **Issue**

---

## Example 6 — Not Issue

**Date:** 18.05.2022 16:58:00  
**Authors:** [PERSON]  
**Title:** No Title  

**Text:**

Refilled both chillers, approximately 200 mL each.

No warning was present.

**Annotation**

Issue Label: **Not Issue**

---

## Example 7 — Not Issue

**Date:** 23.06.2022 09:17:44  
**Authors:** Unknown  
**Title:** Removing old MBI chiller from room  

**Text:**

The old chiller was removed from the room and packed for transport.

Inventory Number: 3457  
Serial No: [SERIAL]

**Annotation**

Issue Label: **Not Issue**

---

# 5 Handling Ambiguous Cases

### Routine Maintenance

Routine maintenance or monitoring actions should be labeled:

**Not Issue**

Examples:

- alignment checks
- system inspection
- monitoring updates

---

### Planned Setup Changes

Planned configuration changes or adjustments should normally be labeled:

**Not Issue**

---

### Multiple Events in One Entry

If an entry contains multiple statements, focus on whether **any technical malfunction is reported**.

If a malfunction occurs → **Issue**

---

# 6 Notes for Annotators

- Read the **entire entry carefully before assigning a label**.
- Focus on whether the entry describes a **technical problem**.
- Ignore irrelevant text such as greetings or copied logs.

If repeated unclear cases appear during annotation, please report them so the guidelines can be improved.