# Answers to questions 1–10

**1. Tell us about yourself.**
I'm a final-year B.Tech CSE student at IIIT Vadodara – Gandhinagar, graduating in May 2027. I'm a computer vision intern at DEECOGS, building a product that turns ordinary phone video into full-body movement analysis for physiotherapists. Before that, I led a two-intern team at IIT Jodhpur's Machine Intelligence Lab, building a multimodal RAG system for chest X-ray question answering.

**2. How did you get interested in this role?**
I got hooked on computer vision when I saw that models can fail quietly, and only careful measurement against ground truth catches it. I explored the field by re-implementing papers like PoseNet, completing the Stanford ML Specialization and NVIDIA's Fundamentals of Deep Learning, and then building real systems in two internships. At DEECOGS my pose pipeline starts with a YOLOX-M person detector, so detection quality limits everything after it, which is why Hypotenuse's work on reliable person detection in CCTV video appeals to me.

**3. A project you're proud of.**
At DEECOGS I built a pipeline that turns ordinary phone video into knee angles: a YOLOX-M person detector and RTMPose find the body, then vector geometry and a Butterworth filter produce smooth joint angles. Against lab motion capture, the knee angles were within 2.9° mean error on one recorded trial and 6.31° on a person held out from development. I also designed a 108-point full-body keypoint schema (later extended to 191) and built a pipeline that combines four pretrained pose models to auto-label 400 COCO people and 2,079 video frames.

**4. A technical issue you faced.**
In my chest X-ray RAG system, different questions about the same X-ray kept returning identical evidence. I measured the overlap of the top-3 results across questions and got a Jaccard score of 1.00, which showed retrieval was ignoring the question. I rebuilt retrieval to fuse image and text search with Reciprocal Rank Fusion and added question-aware reranking, which cut the overlap to 0.27.

**5. A skill you'd like to improve.**
I want to get better at training and fine-tuning models end to end: building data pipelines, running and debugging training, evaluating honestly, and making inference efficient on CPU. I'd first use it to train one student model on the keypoint labels I generated and validate it against motion capture, and the same skills apply directly to fine-tuning person detectors for CCTV footage.

**6. List vs tuple.**
A list is mutable and a tuple is immutable. Use a list for items that change, like a shopping cart (`cart = ["milk", "bread"]`). Use a tuple for fixed values, like a coordinate (`point = (12.5, 7.3)`).

**7. `append` vs `extend`.**
- `items.append([3, 4])` gives `[1, 2, [3, 4]]`: the whole list is added as one element.
- `items.extend([3, 4])` gives `[1, 2, 3, 4]`: each element is added separately.

**8. Indexing and slicing.**
- `names[-1]` returns `"Aman"`, the last element.
- `names[1:3]` returns `["Ravi", "Neha"]`, from index 1 up to but not including 3.

**9. `print()` vs `return`.**
`print()` only shows a value on screen; a function that only prints returns `None`. `return` sends the value back to the caller so it can be stored or reused. Use `return` when another part of the program needs the result.

**10. `count_vowels`.**
```python
def count_vowels(text):
    return sum(1 for ch in text.lower() if ch in "aeiou")

print(count_vowels("Hello World"))  # 3
```
