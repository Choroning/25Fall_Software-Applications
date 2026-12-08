# Course Information

[Repository Guide](README.md) | [English](Course-Information.md) | [한국어](Course-Information.ko.md)

> **Last Updated:** 2026-12-08

## Table of Contents

- [1. Instructor and Research Lab](#1-instructor-and-research-lab)
- [2. Schedule and Class Format](#2-schedule-and-class-format)
- [3. Assessment](#3-assessment)
- [4. Course Policies](#4-course-policies)
- [5. Weekly Plan and Progress](#5-weekly-plan-and-progress)
- [6. References](#6-references)

---

<br>

## 1. Instructor and Research Lab

- **Instructor:** Prof. Heechan Chae
- **Office Hours:** Weekdays 09:00 ~ 17:00, in the instructor's office, Room 514, Industry-Academic Cooperation Building.

---

<br>

## 2. Schedule and Class Format

- **Course Description:** Deep learning is now widely used in various software application fields such as images, sound, and text. Going beyond theory, students learn the data processing techniques and deep learning models used in practice in various application fields and practice applying them.
- **Course Type:** Major elective
- **Department:** Department of Computer Science and Software Engineering
- **Intended For:** Fourth-year students
- **Prerequisites:** The recommended prerequisites and enrollment requirements are basic Python practice skills and basic machine learning concepts.
- **Credits:** 3 credits (3 hours per week)
- **Class Times:** Tuesday periods 5-7 (13:00 ~ 15:50)
- **Classroom:** Room 7-315
- **Class Format:** Classes are held face to face in principle; each theory lecture on deep learning applications is followed by practice, and an individual project proposal based on the lectures is presented at the end of the semester. Practice sessions used Jupyter notebooks written with PyTorch and run on Google Colab.

---

<br>

## 3. Assessment

| Item | Weight |
|:-----|-----:|
| Quizzes (assignments and presentation) | 25% |
| Midterm Exam | 30% |
| Final Exam | 35% |
| Participation | 10% |

- **Grading:** Assessment scores are disclosed.
- **Assignments:** Two report assignments were given, a survey of image processing (deep learning) research papers (Week 5) and a summary of the GPT paper (Week 11), and their explanations are in the [`Coursework` index](Coursework/README.md).
- **Quizzes:** The quiz component consists of the assignments and an individual project proposal presentation. In Weeks 13-15, each student presented a proposal for an artificial intelligence application project that uses deep learning for about 5 minutes; the topic was free, and the presentations were assessed on feasibility, technical understanding, creativity, and similar criteria. Students were encouraged to include the problem definition and solution, the dataset, a specific deep learning model, and how the output of the deep learning model would be used.
- **Midterm Exam:** Held in Week 8 (10/21).
- **Midterm Exam Scope:** from the `1_소프트웨어응용_딥러닝기초` deck through the `5_소프트웨어응용_영상처리3` deck, that is, Lectures 1-5.
- **Final Exam:** Held in Week 16 (12/16).
- **Final Exam Scope:** from the `6_소프트웨어응용_소리처리` deck through the `9_소프트웨어응용_경량모델` deck, that is, Lectures 6-9.

---

<br>

## 4. Course Policies

- **Attendance:** Attendance is checked.

---

<br>

## 5. Weekly Plan and Progress

| Week | Class Dates (Tue) | Planned Topic | Lecture Decks Covered |
|:-----|:-----|:-----|:-----|
| W01 | 9/2 | Introduction |  |
| W02 | 9/9 | Deep learning fundamentals 1 | 1_소프트웨어응용_딥러닝기초 (Deep Learning Fundamentals)<br>1-1_load_vgg.ipynb |
| W03 | 9/16 | Image processing basics | 2_소프트웨어응용_CNN_RNN (CNN and RNN)<br>2_CNNRNN.ipynb |
| W04 | 9/23 | Image processing applications 1 | 3_소프트웨어응용_영상처리1 (Image Processing 1)<br>3-1_training_tutorial.ipynb<br>3-2_ResNet_simple.ipynb |
| W05 | 9/30 | Image processing applications 2 | 4_소프트웨어응용_영상처리2 (Image Processing 2)<br>Assignment #1 (due 10/17) |
| W06 | 10/7 | Sound processing basics | No class (Chuseok holidays) |
| W07 | 10/14 | Sound processing applications 1 | 5_소프트웨어응용_영상처리3 (Image Processing 3) |
| W08 | 10/21 | Midterm Exam |  |
| W09 | 10/28 | Text processing basics | 6_소프트웨어응용_소리처리 (Sound Processing) |
| W10 | 11/4 | Text processing applications 1 | 7_소프트웨어응용_자연어처리1 (Natural Language Processing 1) |
| W11 | 11/11 | Text processing applications 2 | 8_소프트웨어응용_자연어처리2 (Natural Language Processing 2)<br>Assignment #2 (due 11/21) |
| W12 | 11/18 | Lightweight models | 9_소프트웨어응용_경량모델 (Lightweight Models)<br>Proposal presentation announcement |
| W13 | 11/25 | LLM applications | Individual project proposal presentations |
| W14 | 12/2 | Presentation sessions | Individual project proposal presentations |
| W15 | 12/9 | Presentation sessions | Individual project proposal presentations |
| W16 | 12/16 | Final Exam |  |

---

<br>

## 6. References

| Type | Contents |
|:-----|:-----|
| Textbook | No designated textbook; lectures use the lecture slides distributed by the instructor |
| Lecture Slides | Nine lecture slide decks (pptx) and four Jupyter notebooks for practice distributed by the instructor |
| Designated Book | I. Oh and J. Lee, *IT CookBook, 파이썬으로 만드는 인공지능* (Artificial Intelligence with Python). Seoul, South Korea: Hanbit Academy, 2021. |
| Designated Book | Y. Ogawa, *만들면서 배우는 파이토치 딥러닝*, 박광수, Trans. Seoul, South Korea: Hanbit Media, 2021. The original is Y. Ogawa, *つくりながら学ぶ! PyTorchによる発展ディープラーニング* (Mynavi Publishing, 2019). The Week 2 practice notebook (`1-1_load_vgg.ipynb`) follows the VGG example in Chapter 1 of this book. |
