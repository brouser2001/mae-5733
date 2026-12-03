---
format:
  pdf:
    pdf-engine: xelatex
    documentclass: article
    fontsize: 11pt
    linestretch: 1.0
    toc: false
    number-sections: false
    colorlinks: true
    geometry:
      - top=0.75in
      - bottom=0.75in
      - left=1in
      - right=1in
    include-in-header:
      text: |
        \setlength{\parskip}{3pt}
        \setlength{\parindent}{0pt}
---

This laboratory assignment is designed to teach students Low Rank Adaptation (LoRA). This topic is suitable for students studying the fundamental mechanics of neural networks as well as deep learning. This lab is organized into sections which are expected to take from 30 minutes to an hour to complete on average. [Michael Brenndoerfer's textbook](https://mbrenndoerfer.com/writing/lora-mathematics-low-rank-adaptation-formulas) was used as inspiration on how to organize the sections for learning and may be beneficial to provide to students in addition to the assignment notebook.

### 1. Neural Network Implementation

This section serves as a refresher on basic neural network concepts for students who have a general familiarity with the subject. Here students are expected to familiarize themselves with the code in order to extend their understanding of LoRA later on. Checkpoints are included throughout this section in order for students to gauge their own understanding of the developed code structure.

### 2. Network Optimization

Similar to the previous section, students are again expected to familiarize themselves with the network optimization algorithm code in order to understand how weight updates occur. This is critical for them as future sections greatly benefit from understanding how to effectively apply the chain rule and hoe gradients back propagate.

### 3. Fine Tuning

This section begins the portion of the lab which exposes students to new concepts. Students are expected to investigate the mechanics of fine tuning which includes topics such as forgetting and over fitting. Additionally SVD is introduced here to allude to the purpose of decreased rank approximation. 

### 4. LoRA Implementation

The basic mechanism's for LoRA implementation are given to the students here. Specifically they are exposed to the equations required for forward and backward propagation with frozen weights. Students are expected to implement the given equations in code by extending the neural network classes introduced in sections 1 and 2. By the end of this section students should understand the general workflow of using LoRA for task specific training.

### 5. Exercises

Here three tasks are given to the student to enhance their understanding by facilitating exploration of specific LoRA topics. These include the effect of rank choice, initialization method, and scaling hyper parameter choice. This section is free form and students are expected to demonstrate their understanding by using their developed code to answer open ended questions. 

## Expected AI Usage {style="text-align: center;"}

In addition to the lab notebook, instructors are encouraged to give students the chapter from [the textbook](https://mbrenndoerfer.com/writing/lora-mathematics-low-rank-adaptation-formulas){.uri} as well as the original [paper](https://arxiv.org/pdf/2106.09685). Student's using AI to complete sections of this lab may struggle to understand how the custom classes interface with each other and may find it easier to use the examples in the text to implement their own solutions rather than trying to force an LLM to use code it isn't familiar with. Additionally, student's answers to the open ended discussion questions should match the general answers found in the text.