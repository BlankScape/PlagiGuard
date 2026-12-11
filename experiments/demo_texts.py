"""Hand-written SYNTHETIC demonstration texts (NOT a benchmark).

For each of 8 topics:  S = source text, P = hand-paraphrased version of S (same sources, different
wording and reference numbering/style), N = a different text on the same topic (legitimate topical
overlap, not a paraphrase of S). V (verbatim-with-edits) is derived from S programmatically.

The texts are short, written for demonstrating and unit-testing the pipeline. Bibliographic details
are given for illustration; they are not part of any claim of this software.
"""

TOPICS = {}

# ----------------------------------------------------------------------------- 1 Transformers
TOPICS[1] = dict(
S="""Recurrent networks long dominated sequence transduction, but their sequential computation limits parallelism during training. Vaswani et al. introduced the Transformer at Google in 2017, replacing recurrence entirely with multi-head self-attention [1]. The architecture achieved a BLEU score of 28.4 on the WMT 2014 English-to-German translation task and trained in a fraction of the time required by earlier systems. Devlin and colleagues later pre-trained a bidirectional Transformer encoder called BERT on large unlabelled corpora, which set new records on eleven natural language processing benchmarks [2]. Brown et al. at OpenAI scaled the decoder side of the Transformer to 175 billion parameters in GPT-3 and showed strong few-shot behaviour [3]. Together these results explain why attention-based models now underpin most modern language technology.

References
[1] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, "Attention is all you need," in Advances in Neural Information Processing Systems, 2017.
[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in Proc. NAACL-HLT, 2019, doi:10.18653/v1/N19-1423.
[3] T. Brown et al., "Language models are few-shot learners," in Advances in Neural Information Processing Systems, 2020.
""",
P="""Sequence transduction was for many years the domain of recurrent networks, whose step-by-step computation makes training hard to parallelise. In 2017 a Google team led by Vaswani proposed the Transformer, which dispenses with recurrence and relies solely on multi-head self-attention [2]. On the WMT 2014 English-to-German benchmark it reached 28.4 BLEU while needing far less training time than previous models. BERT, a bidirectional Transformer encoder pre-trained by Devlin and co-authors on unlabelled text, then improved the state of the art on eleven NLP benchmarks [1]. OpenAI researchers led by Brown enlarged the Transformer decoder to 175 billion parameters for GPT-3, which displayed impressive few-shot learning [3]. Taken together, these findings account for the dominance of attention-based architectures in present-day language technology.

References
[1] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL-HLT. https://doi.org/10.18653/v1/N19-1423
[2] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention is all you need. Advances in Neural Information Processing Systems.
[3] Brown, T., et al. (2020). Language models are few-shot learners. Advances in Neural Information Processing Systems.
""",
N="""Efficient inference remains a central obstacle to deploying large language models on edge devices. Knowledge distillation, as demonstrated by Sanh et al. with DistilBERT, compresses BERT by 40 percent while retaining most of its language understanding capability [1]. Quantisation to eight-bit integers further reduces memory traffic, although the accuracy loss grows for smaller models. In our experiments on a Raspberry Pi 4, a distilled encoder processed roughly twenty sentences per second. We conclude that compression, rather than architecture search, is the more practical route for mobile deployment. The original Transformer of Vaswani et al. [2] is nonetheless the starting point for every model we compress.

References
[1] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.
[2] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, "Attention is all you need," in Advances in Neural Information Processing Systems, 2017.
""")

# ----------------------------------------------------------------------------- 2 ResNet
TOPICS[2] = dict(
S="""Increasing network depth improved image classification accuracy, yet very deep plain networks became harder to optimise because of a degradation problem. He et al. at Microsoft Research addressed this in 2015 by adding identity shortcut connections that let layers learn residual functions [1]. Their 152-layer ResNet won the ILSVRC 2015 classification task with a top-5 error of 3.57 percent on ImageNet. Earlier, Krizhevsky, Sutskever and Hinton had shown with AlexNet that deep convolutional networks trained on GPUs could transform visual recognition [2]. Simonyan and Zisserman at Oxford then demonstrated with VGG that depth with small 3x3 filters was a key ingredient [3]. Residual learning has since become a standard building block in vision and beyond.

References
[1] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in Proc. IEEE CVPR, 2016, doi:10.1109/CVPR.2016.90.
[2] A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," in Advances in Neural Information Processing Systems, 2012.
[3] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in Proc. ICLR, 2015.
""",
P="""Deeper networks tend to classify images more accurately, but when plain architectures grow very deep they suffer from a degradation problem that makes optimisation difficult. A Microsoft Research team (He et al., 2016) tackled the issue with identity skip connections, so that stacked layers fit residual mappings. The resulting 152-layer ResNet took first place in the 2015 ILSVRC classification challenge, achieving 3.57 percent top-5 error on ImageNet. This followed AlexNet (Krizhevsky et al., 2012), which showed that GPU-trained deep convolutional networks could revolutionise visual recognition, and VGG (Simonyan & Zisserman, 2015), from Oxford, which highlighted the importance of depth built from small 3x3 filters. Residual blocks have since become a standard component well outside computer vision.

References
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. IEEE CVPR. https://doi.org/10.1109/CVPR.2016.90
Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. Advances in Neural Information Processing Systems.
Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. ICLR.
""",
N="""Data augmentation is an inexpensive way to improve generalisation when labelled images are scarce. Random cropping, horizontal flipping and colour jitter are standard in ImageNet training pipelines, and Cubuk et al. showed that learned augmentation policies can add further gains (Cubuk et al., 2019). We evaluate these techniques on a small dataset of 5,000 chest X-ray images collected at a regional hospital in Pune. Contrary to our expectation, colour jitter gave no benefit for greyscale radiographs, whereas elastic deformations did. Our results suggest that augmentation policies should be selected for each imaging modality. Residual networks (He et al., 2016) served as the backbone for all experiments.

References
Cubuk, E. D., Zoph, B., Mane, D., Vasudevan, V., & Le, Q. V. (2019). AutoAugment: Learning augmentation strategies from data. CVPR.
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. IEEE CVPR. https://doi.org/10.1109/CVPR.2016.90
""")

# ----------------------------------------------------------------------------- 3 Sentence-BERT
TOPICS[3] = dict(
S="""Measuring semantic textual similarity with BERT requires feeding both sentences through the network jointly, which makes large-scale comparison prohibitively expensive. Reimers and Gurevych proposed Sentence-BERT in 2019, a siamese architecture that produces fixed-size sentence embeddings comparable with cosine similarity [1]. Finding the most similar pair in a collection of 10,000 sentences drops from about 65 hours with BERT to roughly five seconds with Sentence-BERT. The approach builds on the pre-trained encoder introduced by Devlin et al. [2]. Subsequent work has used these embeddings for clustering, semantic search and paraphrase mining. We argue that sentence embeddings are well suited to detecting paraphrased passages in academic text.

References
[1] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in Proc. EMNLP-IJCNLP, 2019, doi:10.18653/v1/D19-1410.
[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in Proc. NAACL-HLT, 2019, doi:10.18653/v1/N19-1423.
""",
P="""Using BERT to judge how similar two sentences are demands that both be processed together in a single pass, so comparing large collections becomes impractically costly. In 2019 Reimers and Gurevych presented Sentence-BERT, a siamese network that yields fixed-length sentence vectors which can be compared with cosine similarity [2]. Locating the closest pair among 10,000 sentences shrinks from roughly 65 hours using BERT to about 5 seconds with Sentence-BERT. It is built on the pre-trained encoder of Devlin et al. [1]. Later studies have applied such embeddings to clustering, semantic search and paraphrase mining. Sentence embeddings, in our view, are a good fit for finding paraphrased passages in scholarly writing.

References
[1] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL-HLT. https://doi.org/10.18653/v1/N19-1423
[2] Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. EMNLP-IJCNLP. https://doi.org/10.18653/v1/D19-1410
""",
N="""Lexical baselines remain competitive for detecting verbatim copying. TF-IDF vectors compared with cosine similarity flag near-identical passages quickly and require no pre-trained model. However, Foltynek et al. noted in their 2019 survey that such methods struggle when authors rewrite or translate text [1]. We measured recall on a corpus of 300 paraphrased paragraphs and found that character n-gram fingerprints retrieved fewer than half of them. Combining lexical and semantic features is therefore attractive, since BERT-style embeddings [2] were not designed for exact string overlap.

References
[1] T. Foltynek, N. Meuschke, and B. Gipp, "Academic plagiarism detection: A systematic literature review," ACM Computing Surveys, 2019, doi:10.1145/3345317.
[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in Proc. NAACL-HLT, 2019, doi:10.18653/v1/N19-1423.
""")

# ----------------------------------------------------------------------------- 4 Citation-based detection
TOPICS[4] = dict(
S="""Citation-based plagiarism detection examines the pattern of references in a document instead of its wording. Gipp, Meuschke and Beel compared text-based and citation-based detectors on the GuttenPlag documentation and found that citation analysis exposed disguised plagiarism that text tools missed [1]. Two core ideas are the Longest Common Citation Sequence, which counts identical citations occurring in the same order in two documents, and Citation Proximity Analysis, which rewards sources cited close together. Gipp argued in his 2014 monograph that co-citation proximity forms a language-independent fingerprint of a text [2]. A 2019 systematic review of 239 papers by Foltynek, Meuschke and Gipp concluded that citation-based methods are less mature than lexical ones [3]. They work best for documents with a dense citation structure, such as scientific articles.

References
[1] B. Gipp, N. Meuschke, and J. Beel, "Comparative evaluation of text- and citation-based plagiarism detection approaches using GuttenPlag," in Proc. ACM/IEEE Joint Conference on Digital Libraries (JCDL), 2011.
[2] B. Gipp, "Citation-based plagiarism detection: Detecting disguised and cross-language plagiarism using citation pattern analysis," Springer Vieweg, 2014.
[3] T. Foltynek, N. Meuschke, and B. Gipp, "Academic plagiarism detection: A systematic literature review," ACM Computing Surveys, 2019, doi:10.1145/3345317.
""",
P="""Rather than looking at wording, citation-based plagiarism detection studies how references are arranged in a text. In a comparison on the GuttenPlag documentation, Gipp, Meuschke and Beel showed that citation analysis revealed disguised plagiarism which text-based tools overlooked (Gipp et al., 2011). The Longest Common Citation Sequence counts identical citations that occur in the same order in two documents, while Citation Proximity Analysis gives more weight to sources that are cited close to one another. In his 2014 monograph Gipp argued that the proximity of co-citations forms a fingerprint of a text that does not depend on language (Gipp, 2014). Foltynek, Meuschke and Gipp reviewed 239 papers in 2019 and concluded that citation-based approaches are less mature than lexical ones (Foltynek et al., 2019). The methods perform best on documents with dense citations, for example scientific articles.

References
Foltynek, T., Meuschke, N., & Gipp, B. (2019). Academic plagiarism detection: A systematic literature review. ACM Computing Surveys. https://doi.org/10.1145/3345317
Gipp, B. (2014). Citation-based plagiarism detection: Detecting disguised and cross-language plagiarism using citation pattern analysis. Springer Vieweg.
Gipp, B., Meuschke, N., & Beel, J. (2011). Comparative evaluation of text- and citation-based plagiarism detection approaches using GuttenPlag. Proceedings of the ACM/IEEE Joint Conference on Digital Libraries (JCDL).
""",
N="""Extracting references automatically from PDF files is error-prone because journals use many different layouts. GROBID, an open-source library created by Patrice Lopez, applies conditional random fields to parse bibliographic strings into structured fields such as authors, title and year [1]. Parsing quality matters for plagiarism analysis, because a citation that cannot be resolved cannot be compared reliably with a citation in another document. In practice we found that scanned theses and documents with footnote-style references caused most failures. Foltynek et al. also point out that many detection systems ignore references altogether [2].

References
[1] P. Lopez, "GROBID: Combining automatic bibliographic data recognition and term extraction for scholarship publications," in Research and Advanced Technology for Digital Libraries (ECDL), 2009.
[2] T. Foltynek, N. Meuschke, and B. Gipp, "Academic plagiarism detection: A systematic literature review," ACM Computing Surveys, 2019, doi:10.1145/3345317.
""")

# ----------------------------------------------------------------------------- 5 GANs
TOPICS[5] = dict(
S="""Generative adversarial networks were introduced by Goodfellow and colleagues at the Universite de Montreal in 2014 [1]. A generator network maps random noise to samples while a discriminator learns to tell them apart from real data, and the two are trained in a minimax game. Radford, Metz and Chintala later stabilised training for images with the convolutional DCGAN architecture [2]. Arjovsky, Chintala and Bottou replaced the original Jensen-Shannon objective with the Wasserstein distance to reduce mode collapse [3]. Despite these advances, evaluating generative models is still an open problem.

References
[1] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, "Generative adversarial nets," in Advances in Neural Information Processing Systems, 2014.
[2] A. Radford, L. Metz, and S. Chintala, "Unsupervised representation learning with deep convolutional generative adversarial networks," in Proc. ICLR, 2016.
[3] M. Arjovsky, S. Chintala, and L. Bottou, "Wasserstein generative adversarial networks," in Proc. ICML, 2017.
""",
P="""In 2014 Goodfellow and his co-authors at the Universite de Montreal proposed generative adversarial networks [3]. Random noise is turned into samples by a generator, and a discriminator is trained to distinguish those samples from real data; both networks play a minimax game against each other. The convolutional DCGAN architecture of Radford, Metz and Chintala later made image training more stable [1]. To limit mode collapse, Arjovsky, Chintala and Bottou swapped the original Jensen-Shannon objective for the Wasserstein distance [2]. Even with this progress, how best to evaluate generative models remains unresolved.

References
[1] A. Radford, L. Metz, and S. Chintala, "Unsupervised representation learning with deep convolutional generative adversarial networks," in Proc. ICLR, 2016.
[2] M. Arjovsky, S. Chintala, and L. Bottou, "Wasserstein generative adversarial networks," in Proc. ICML, 2017.
[3] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, "Generative adversarial nets," in Advances in Neural Information Processing Systems, 2014.
""",
N="""Denoising diffusion probabilistic models of Ho, Jain and Abbeel generate images by reversing a gradual noising process [1]. Unlike generative adversarial networks [2], they are trained with a simple regression objective and avoid the instabilities of adversarial training. The price is slow sampling, because hundreds of network evaluations are needed for each image. Researchers at Stability AI and elsewhere have therefore concentrated on faster samplers and on running diffusion in a compressed latent space. For small laboratories, diffusion has become the default choice for image synthesis.

References
[1] J. Ho, A. Jain, and P. Abbeel, "Denoising diffusion probabilistic models," in Advances in Neural Information Processing Systems, 2020.
[2] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio, "Generative adversarial nets," in Advances in Neural Information Processing Systems, 2014.
""")

# ----------------------------------------------------------------------------- 6 Deep RL
TOPICS[6] = dict(
S="""Deep reinforcement learning combines neural function approximation with reward-driven decision making. Mnih et al. at DeepMind trained a deep Q-network that reached human-level performance on many Atari 2600 games directly from pixels [1]. Silver and colleagues later combined deep networks with Monte Carlo tree search in AlphaGo, which defeated the European Go champion Fan Hui [2]. Schulman et al. at OpenAI proposed Proximal Policy Optimization, a simpler policy-gradient method that has become a popular default [3]. These algorithms differ in sample efficiency and stability, but all rely on large amounts of simulated experience.

References
[1] V. Mnih et al., "Human-level control through deep reinforcement learning," Nature, 2015, doi:10.1038/nature14236.
[2] D. Silver et al., "Mastering the game of Go with deep neural networks and tree search," Nature, 2016, doi:10.1038/nature16961.
[3] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
""",
P="""Neural function approximation and reward-driven decision making are brought together in deep reinforcement learning. A deep Q-network trained by Mnih and colleagues at DeepMind attained human-level play on numerous Atari 2600 titles using only raw pixels (Mnih et al., 2015). AlphaGo, by Silver et al., paired deep networks with Monte Carlo tree search and beat the European Go champion Fan Hui (Silver et al., 2016). At OpenAI, Schulman and co-authors put forward Proximal Policy Optimization, a simpler policy-gradient algorithm that is now widely used by default (Schulman et al., 2017). The methods differ in how sample-efficient and stable they are, yet every one of them depends on vast amounts of simulated experience.

References
Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature. https://doi.org/10.1038/nature14236
Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search. Nature. https://doi.org/10.1038/nature16961
""",
N="""Offline reinforcement learning aims to learn policies from a fixed dataset of logged interactions, without further exploration. This is attractive in healthcare and robotics, where experimentation is costly or unsafe. Levine and colleagues give a tutorial treatment of the field and list distributional shift as its central difficulty [1]. Online methods such as the deep Q-network of Mnih et al. [2] assume that the agent can try out its own actions, so they tend to extrapolate badly when trained on static data. Conservative value estimation is currently the most common remedy.

References
[1] S. Levine, A. Kumar, G. Tucker, and J. Fu, "Offline reinforcement learning: Tutorial, review, and perspectives on open problems," arXiv:2005.01643, 2020.
[2] V. Mnih et al., "Human-level control through deep reinforcement learning," Nature, 2015, doi:10.1038/nature14236.
""")

# ----------------------------------------------------------------------------- 7 AlphaFold
TOPICS[7] = dict(
S="""Predicting a protein's three-dimensional structure from its amino acid sequence has been a grand challenge in biology for fifty years. Jumper et al. at DeepMind presented AlphaFold 2, which achieved a median backbone accuracy of 0.96 angstrom in the CASP14 assessment [1]. Baek and colleagues at the University of Washington developed RoseTTAFold, a three-track network that reached comparable accuracy on many targets [2]. The AlphaFold Protein Structure Database, built with EMBL-EBI, has since released predicted structures for over 200 million proteins [3]. Accurate structure prediction is already accelerating drug discovery and enzyme engineering.

References
[1] J. Jumper et al., "Highly accurate protein structure prediction with AlphaFold," Nature, 2021, doi:10.1038/s41586-021-03819-2.
[2] M. Baek et al., "Accurate prediction of protein structures and interactions using a three-track neural network," Science, 2021, doi:10.1126/science.abj8754.
[3] M. Varadi et al., "AlphaFold Protein Structure Database: massively expanding the structural coverage of protein-sequence space with high-accuracy models," Nucleic Acids Research, 2022, doi:10.1093/nar/gkab1061.
""",
P="""For half a century, working out a protein's three-dimensional shape from its amino acid sequence was one of the great unsolved problems in biology. At the CASP14 assessment, AlphaFold 2 from Jumper and colleagues at DeepMind reached a median backbone accuracy of 0.96 angstrom (Jumper et al., 2021). A three-track network named RoseTTAFold, built by Baek et al. at the University of Washington, matched that accuracy on many targets (Baek et al., 2021). Together with EMBL-EBI, DeepMind has since released predicted structures for more than 200 million proteins through the AlphaFold Protein Structure Database (Varadi et al., 2022). Reliable structure prediction is already speeding up drug discovery and enzyme engineering.

References
Baek, M., et al. (2021). Accurate prediction of protein structures and interactions using a three-track neural network. Science. https://doi.org/10.1126/science.abj8754
Jumper, J., et al. (2021). Highly accurate protein structure prediction with AlphaFold. Nature. https://doi.org/10.1038/s41586-021-03819-2
Varadi, M., et al. (2022). AlphaFold Protein Structure Database: massively expanding the structural coverage of protein-sequence space with high-accuracy models. Nucleic Acids Research. https://doi.org/10.1093/nar/gkab1061
""",
N="""Molecular dynamics simulation remains the reference method for studying how proteins move over time. Shaw and colleagues at D. E. Shaw Research built Anton, a special-purpose machine that made microsecond-scale simulations routine [1]. A predicted static structure, such as those produced by AlphaFold [2], is only a starting point for such simulations, because function often depends on conformational change. In our group's work at the Indian Institute of Science, we use predicted structures to seed ensembles of short trajectories. Free-energy estimates from these ensembles agreed reasonably with experimental binding data for most of the kinases we tested.

References
[1] D. E. Shaw et al., "Anton, a special-purpose machine for molecular dynamics simulation," Communications of the ACM, 2008.
[2] J. Jumper et al., "Highly accurate protein structure prediction with AlphaFold," Nature, 2021, doi:10.1038/s41586-021-03819-2.
""")

# ----------------------------------------------------------------------------- 8 Federated learning
TOPICS[8] = dict(
S="""Federated learning trains a shared model across many devices without centralising their raw data. McMahan et al. at Google introduced the Federated Averaging algorithm, in which clients perform several local gradient steps before the server averages their updates [1]. Non-identical data distributions across clients can slow convergence, a problem that Li et al. addressed with the FedProx method by adding a proximal term to the local objective [2]. Kairouz and colleagues surveyed open problems including privacy, communication cost and robustness [3]. Federated learning is now deployed for keyboard prediction on mobile phones.

References
[1] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Aguera y Arcas, "Communication-efficient learning of deep networks from decentralized data," in Proc. AISTATS, 2017.
[2] T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, "Federated optimization in heterogeneous networks," in Proc. MLSys, 2020.
[3] P. Kairouz et al., "Advances and open problems in federated learning," Foundations and Trends in Machine Learning, 2021.
""",
P="""Without gathering raw data in one place, federated learning fits a common model over numerous devices. Google researchers McMahan et al. proposed Federated Averaging: every client takes several local gradient steps and the server then averages the resulting updates [3]. When the data on different clients is not identically distributed, convergence can suffer; Li and co-authors responded with FedProx, which adds a proximal term to each client's local objective [1]. A survey by Kairouz et al. covers outstanding problems such as privacy, communication cost and robustness [2]. Today the approach is used in production for next-word prediction on mobile keyboards.

References
[1] T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, "Federated optimization in heterogeneous networks," in Proc. MLSys, 2020.
[2] P. Kairouz et al., "Advances and open problems in federated learning," Foundations and Trends in Machine Learning, 2021.
[3] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Aguera y Arcas, "Communication-efficient learning of deep networks from decentralized data," in Proc. AISTATS, 2017.
""",
N="""Differential privacy gives a formal guarantee that the output of a learning algorithm reveals little about any single training example. Abadi et al. showed how to train deep networks with differentially private stochastic gradient descent by clipping per-example gradients and adding Gaussian noise [1]. The noise lowers accuracy, and the loss grows when the number of participants is small. Applying the same recipe to decentralised training, such as the Federated Averaging setting of McMahan et al. [2], requires careful accounting of how many rounds each user participates in. Our experiments at a hospital consortium in Bengaluru suggest that moderate privacy budgets are achievable only with several hundred participants.

References
[1] M. Abadi, A. Chu, I. Goodfellow, H. B. McMahan, I. Mironov, K. Talwar, and L. Zhang, "Deep learning with differential privacy," in Proc. ACM CCS, 2016.
[2] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Aguera y Arcas, "Communication-efficient learning of deep networks from decentralized data," in Proc. AISTATS, 2017.
""")


def make_verbatim(source: str) -> str:
    """Verbatim copy of S with one body sentence removed and one filler sentence added."""
    body, _, refs = source.partition("\n\nReferences\n")
    sentences = body.replace("\n", " ").split(". ")
    if len(sentences) > 4:
        del sentences[2]
    sentences.insert(len(sentences) - 1, "These observations motivate the remainder of this work")
    return ". ".join(sentences) + "\n\nReferences\n" + refs
