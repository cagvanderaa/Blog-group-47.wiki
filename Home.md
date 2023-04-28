*Blog Deep Learning*
““Learning Counterfactual Representations for Estimating Individual Dose-Response Curves”

Group 47
Clemente van der Aa (c.a.g.vanderaa@student.tudelft.nl 4690451), Lars Bosma (L.J.Bosma-1@student.tudelft.nl, 4967321), Toine Koelmans (T.A.Koelmans@student.tudelft.nl 4806751)

**Introduction**

In this blog post we examine and review the paper with the title “Learning Counterfactual Representations for Estimating Individual Dose-Response Curves”, written by Schwab et al. and released in 2019 (1). The goal of this project was initially to reproduce their results, test their claims and see if any other configuration in hyperparameters would result in even better results. However, we weren’t able to do this due to a number of reasons. This includes a lack of clarity of the authors’ code and documentation, incomplete datasets and because the model was written in an outdated Python version and dependencies. In addition to this, downloading their code and following the README to run it all resulted in all of our laptops crashing. Therefore, we shifted our goal to explaining the paper, recreating a part of the model in Pytorch and reviewing the paper with the criteria used by Raff et al. (2), which are used to quantify the reproducibility of machine learning papers. 


**Summary Paper**

The paper presents a novel approach using deep learning to estimate how individuals may respond to different levels of treatment exposure. This is a crucial problem in various fields, including healthcare, economics, and public policy. The authors highlight that existing methods for estimating counterfactual outcomes from observational data are limited in their ability to estimate individual dose-response curves, especially for settings with multiple treatments and continuous dosage parameters.

To provide some context, a dose-response curve is a graph that shows the relationship between the dose or level of exposure to a treatment and the corresponding response or outcome. Estimating individual dose-response curves is challenging because it requires predicting what would have happened if a specific treatment at a particular dosage was given to a patient in a specific situation. This is a counterfactual question as it involves predicting an outcome that did not occur, and it is typically not feasible to conduct experimental trials to obtain such data due to cost, time, and ethical constraints. Giving patients treatments other than thought to be the right one for example. 

The authors of this paper propose a machine-learning approach that can be extended to any number of treatments with continuous dosage parameters using neural networks. They build on the established potential outcomes framework, which is a well-known statistical framework for estimating counterfactual outcomes, and introduce various performance metrics, model selection criteria, and model architectures to estimate individual dose-response curves. The authors combine the model with regularization schemes such as distribution matching, propensity dropout, and matching on balancing scores to account for treatment assignment bias. This bias occurs when a treated population in the observed data differs significantly from the general population. A model trained on this observed data that minimizes factual error may overfit to the properties of the treated group and not generalize well to the entire population.

The results of the experiments conducted by the authors show that their proposed methods set a new state-of-the-art in estimating individual dose-response curves. Unfortunately, we could not verify those results due to several reasons we will explain now in more detail. 

**Reasons for not being able to reproduce results**

**Outdated Software **

One of the ways to verify their results and claims is to follow their instructions and run their code. In their README the authors specify some dependencies you must install. Unfortunately, they use Python 2.7 (released thirteen years ago) and dependencies from around that time. With some workarounds we installed Python 2.7, but the required dependencies were not supported anymore by the operating system. We tried it on different operating systems, different combinations of newer dependencies, but the code would not run with it. We think that for a deep learning paper to be reproducible, it is not only important to explain how to use their code, but also essential to provide a clear explanation on how to install the required software. Using reasonably up to date software versions would help as well. The authors did not meet these criteria in our opinion as relatively inexperienced users, like us, should also be able to run the code. 

**Lack of clarity and documentation**

Another challenge we faced in trying to reproduce the results of the paper was the lack of clarity and documentation in the authors’ code. The codebase provided by the authors was difficult to understand and navigate due to the absence of proper documentation and comments within the code. The code consisted of numerous scripts, making it challenging to identify the purpose and functionality of each script, and how they fit together to form the complete model pipeline.
Furthermore, the lack of comments within the code made it challenging to decipher the logic and reasoning behind certain design choices and implementation details. This made it time-consuming to understand and modify the code to suit our needs for replication.

**Incomplete dataset**

Three datasets were provided by the authors, of which we believed TCGA to be the most interesting. Another reason why we decided to use the TCGA dataset, is that it was the smallest dataset. This means that training a model using this dataset would be less time-consuming, thus giving us more time to tune hyperparameters and apply further perfections to our code. Unfortunately, the TCGA dataset missed some data. It was supposed to contain 4 different tables containing the following data: clinical, rnaseq, methylation and snp. Of these tables, we were only able to use the clinical and rnaseq data. The absence of these two tables limited us to the utilization of only the clinical and rnaseq dataset. This meant that we only had information on whether patients received radiotherapy or surgery, thus leaving out information on medication and chemotherapy.

**The models**

For the reasons explained above we weren’t able to reproduce the exact DRnet (Dose Response Network) model proposed by the paper. For the sake of getting hands-on experience with the model and to still obtain some results we designed a simplified version of the model designed by the authors. To explain our model, we first provide an overview of the proposed DRNet of the authors. 

**DRNet**
With the DRnet the authors propose a hierarchical architecture that consists of a shared base network and separate head networks for each treatment option, with each head network further divided into equally sized dosage strata to capture the influence of the dosage parameter. The hyperparameter E determines the trade-off between computational performance and the resolution of the dosage values. To attenuate the influence of the dosage parameter within the head layers, the dosage parameter is repeatedly appended to each hidden layer in the head networks.



The proposed hierarchical structure is motivated by the "regress and compare" approach to counterfactual inference, where separate estimators are built for each treatment option. This approach helps alleviate the issue of data-sparsity by enabling information to be shared across the entire range of dosages through the treatment layers and across treatments through the base layers. Model selection is performed using a nearest neighbor approximation of the Mean Integrated Squared Error (MISE) with held-out factual data that has not been used for training. The authors also mention that DRNets can be combined with regularization schemes developed for treatment assignment bias, such as distribution matching, propensity dropout, matching on the entire dataset, and on the batch level.



**Our model**

Our model is a simplified version of the DRNet, designed to examine the probability of cancer recurrence based on gene expression data and the combination of different treatment methods received by cancer patients. Ironically, we named this model the CRNet (Cancer-treatment Response Net). Due to certain constraints, we had to leave out the head layers of the DRNet. Additionally, we assumed that each cancer patient received medication and categorized the treatment into four possible combinations based on the data that was provided through the tables: medication only, medication and radiotherapy, medication and surgery, and all three treatments. In the table below the distribution of these treatment methods can be seen. 

The gene expression data used in our model consists of 9659 samples, each with 20547 features per sample. This data is processed through three base layers. A single base layer in our model is composed of a Linear transformation function followed by a Rectified Linear Unit (ReLU) activation function.

The processed data then flows through one of the four treatment layers, depending on the type of treatment received by the patient. Each treatment layer in our model is composed of a Linear transformation function, followed by a ReLU activation function, then another Linear transformation function, followed by ReLU activation function, and finally another Linear transformation function with an output dimension of 1. This architecture is visualized in the figure below. 



The output of our model is the probability of cancer recurrence based on the gene expression data and the type of treatment received by the patient, which can be used for further analysis and decision-making in cancer treatment. Although our model is a simplified, and modified,  version of the DRNet, it is designed to provide valuable insights into the relationship between gene expression data, treatment type, and cancer recurrence probability.

**Results**

The results section presents several evaluation metrics used to assess the performance of our model in predicting the probability of cancer recurrence based on gene expression data and treatment type. These metrics are commonly used in machine learning to evaluate the performance of classification models. The results are listed in the table below. 



The first metric reported is the Area Under the Receiver Operating Characteristic (ROC) Curve (AUC), which measures the model's ability to distinguish between positive and negative samples. The AUC value ranges from 0 to 1, where a value of 0.5 indicates random guessing and a value of 1 indicates perfect performance. In our model, the AUC value of 0.5046 suggests poor performance in distinguishing between positive and negative samples.

The next metric reported is the Average Precision (AP), which measures the area under the Precision-Recall curve. This metric takes into account both precision and recall and is particularly useful when dealing with imbalanced datasets. A higher AP value indicates better performance, and in our model, the AP value of 0.2993 suggests relatively poor performance in predicting cancer recurrence.

The F1 score is another metric reported, which is the harmonic mean of precision and recall. The F1 score ranges from 0 to 1, with a value of 1 indicating perfect performance. In our model, the F1 score of 0.5983 indicates moderate performance in predicting cancer recurrence.

The Precision and Recall metrics are also reported separately. Precision measures the proportion of true positive samples among all predicted positive samples, while recall measures the proportion of true positive samples among all actual positive samples. In our model, the precision value of 0.5869 suggests that among all the samples predicted to be positive, only about 58.69% were actually positive. The recall value of 0.6138 indicates that among all actual positive samples, only about 61.38% were correctly identified as positive.

Overall, the results suggest that our model has moderate performance in predicting cancer recurrence based on gene expression data and treatment type. However, there is still room for improvement, as the AUC and AP values indicate poor performance in distinguishing between positive and negative samples. Further research and experimentation could be conducted to improve the performance of our model.
 

**Discussion**

The experiments conducted by Schwab et al.  show that their proposed methods set a new state-of-the-art in estimating individual dose-response curves. However, our attempts to reproduce their results were unsuccessful due to various reasons such as outdated software, lack of clarity and documentation, and incomplete datasets.

In the paper the hierarchical architecture is proposed to have beneficial outcomes to the results. In future research it would have been interesting to explore further if this is indeed the case, by comparing the proposed structure to a non-hierarchical variant. 

In conclusion, the paper provides a promising approach to estimate individual dose-response curves using deep learning. However, to improve the reproducibility of machine learning papers, authors should ensure that their code is clear and well-documented, that the datasets used are complete and accessible, and that they provide instructions for installing and running the required software. It is important to note that reproducibility is crucial to advancing research and enabling the broader scientific community to build on the work of others.

Overview of roles within the group: 
Lars: co-responsible for the design of the new model and creating the results;
Toine:  co-responsible for the design of the new model and creating the results;
Clemente: responsible for running the original code, doing the reproducibility review and writing the blog; 

**References**
Patrick Schwab,  Lorenz Linhardt,  Stefan Bauer, Joachim M. Buhmann, Walter Karlen. 2019. " The Thirty-Fourth AAAI Conference on Artificial Intelligence https://arxiv.org/abs/1902.00981
Zachary C. Lipton,  Jacob Steinhardt. 2018. “Troubling Trends in Machine Learning Scholarship”. https://arxiv.org/abs/1807.03341v2

