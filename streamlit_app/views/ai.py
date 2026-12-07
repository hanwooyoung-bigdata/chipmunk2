"""TAB 4: AI — ethics statement, what AI did and what we did, reflections and contributions (same text as the R app).
Cells hold HTML (text already escaped, paragraphs joined with <br><br>), as in the R Shiny tables."""
import pandas as pd
import streamlit as st

from common import card_header, html_table, md

AI_TABLE = pd.DataFrame({'Tab': ['PCA', 'Data 1', 'Data 2', 'AI'],
 'R Shiny (AI vs Team)': ['We came up with the analysis ideas: why only boots work well, the 5-check, one-vs-rest '
                          'and same-scale t-tests. We checked the AI output, found bugs and asked for simpler '
                          'explanations. We also chose what stays in the app and explained why sandals, shoes and '
                          'slippers are hard to tell apart.',
                          'We discussed how to build on the topic from Project 2 and how to test the hypotheses we '
                          'had set up. In Project 2 we looked at how much English had increased in Korean songs. '
                          'This time we broadened the question to whether the emotions and scenes in the songs had '
                          'also come to resemble pop songs. As we ran more analyses, the question itself shifted '
                          "from 'Did K-pop get closer to pop?' to 'How did it get closer?', so we tied the emotion "
                          'analysis and the scene analysis into one storyline. We then turned the key insights into '
                          'a recommendation feature that finds K-pop songs from scene and emotion keywords or from a '
                          'favorite pop song. We designed the UI to convey not only the results but also the '
                          'analysis process behind them.',
                          'We cleaned the airport data, chose the topic and changed direction when the first idea '
                          '(exit rate of new LCC routes) failed because seasonal routes had been counted as stopped. '
                          'We checked every AI result, removed unverified claims and asked for 5 years of data '
                          'instead of 1–2 years. Finally, we built the story (seasons &gt; flights &gt; transfer '
                          'buffer &gt; checks), chose the Americas focus and decided what stays in the app.',
                          "<b>PCA:</b> AI improved the UI and built the Upload tab. It turned the team's ideas into "
                          'code, ran the tests for tabs 2–4 and suggested standardising the PCs. It also wrote the '
                          'example that explains it.<br><br><b>Data 1:</b> AI helped us find external resources to '
                          'support our analysis. It also showed us results from several approaches to the same '
                          'question, which we used as a reference when setting the direction of our analysis. When '
                          'we reviewed the analysis as a whole, AI pointed out logical gaps and errors, and we '
                          'recalculated from the original data to correct them. For the UI, we either refined it '
                          'directly in R Shiny or first built several layout options in HTML, compared them, and '
                          'then moved the chosen one into R code. AI helped us in both cases.<br><br><b>Data 2:</b> '
                          "AI turned the team's analysis ideas into code and built the charts for tabs 1–5. It ran "
                          'the calculations (supply response, transfer buffer, 5-year checks) and suggested clearer '
                          'measures, such as passengers per day and "busiest ÷ quietest month". It drafted the '
                          'explanations and rewrote them when the team found claims that were not backed by the '
                          'data.'],
 'Streamlit (AI vs Team)': ['We gave AI our finished R Shiny code and the same data files, and explained which parts '
                            'had to stay the same: the 64 × 64 grayscale images, the PC scores, the '
                            'five-nearest-neighbour vote with its tie-break rule, and the saved accuracy results. '
                            'When the Streamlit app was ready, we ran it ourselves and tested the same shoes as in '
                            'the R Shiny app, including the tied-vote examples (IDs 26, 43, 575 and 2), to check '
                            'that the Top 5 shoes, the predictions and the leave-one-out accuracies were the same. '
                            'We also compared the eigenshoes, the category maps and the confusion matrix graph by '
                            'graph. When something was different or an error appeared, we described the problem to '
                            'AI and tested the fixed version again, until both apps gave the same results.',
                            'We gave AI the lyrics data files and our R Shiny Data 1 tab, and listed what the '
                            'Streamlit version had to include: every analysis step, graph and table, and the song '
                            'recommendation features. We then ran both apps with the same settings and checked that '
                            'the numbers, graphs and recommendations were the same. We also made sure that the '
                            'explanation texts and conclusions were the ones we had written for the R Shiny app, and '
                            'asked AI to fix any differences we found.',
                            'We gave AI the cleaned route data and our R Shiny Data 2 tab, and explained the '
                            'definitions it had to keep, such as local and transfer passengers, passengers per day '
                            'and the years left out because of COVID. After the Streamlit app was built, we went '
                            'through all five tabs and compared the key numbers with the R Shiny app: the size of '
                            'the season in each region, the supply response of each airline type and the transfer '
                            'buffer on the Americas routes. We checked that the graphs show the same patterns and '
                            'that the questions, explanations and insights are the ones we wrote, and asked AI to '
                            'correct anything that did not match.',
                            'AI wrote the whole Python Streamlit app from our R Shiny code. It translated the PCA '
                            '(NumPy), the shoe search, the accuracy calculations and the method comparison, rebuilt '
                            'the Data 1 and Data 2 analyses with pandas, redrew all interactive graphs with Plotly, '
                            'turned the R Shiny controls into Streamlit widgets, and saved the heavy results to '
                            'files so that the app loads quickly. It also fixed the errors we reported until the '
                            'results matched the R Shiny app.']})

AI_REFLECTION = pd.DataFrame({'Member': ['박선우', '송현정', '한우영', '신유진', 'Florian Urthaler'],
 'Reflection': ['AI mainly served as a tool for directly implementing my ideas into code. It also helped guide the '
                'data analysis process by exploring different analytical approaches and presenting visualizations of '
                'the results. However, some of the visualizations and explanations provided by AI contained errors, '
                'and the biggest issue was that its reasoning sometimes involved significant logical leaps. '
                'Therefore, rather than directly incorporating AI-generated results, it was essential to '
                'double-check whether the results actually supported the interpretations and conclusions. Through '
                'this experience, I learned that AI-generated outputs should not be trusted without critical '
                'evaluation.',
                'In Data 2, AI helped me quickly explore the data, write the preprocessing code, compute statistics '
                'and build the graphs. But it often over-interpreted the results. It presented a small gap as a real '
                'effect, called local passengers "Koreans" although the data has no nationality, and counted '
                'seasonal routes as routes that had stopped. I found these problems by checking the numbers and '
                'graphs myself, and we tested them again with confidence intervals and several years of '
                'data.<br><br>I also learned how much explanation matters. Because I worked on the analysis from the '
                'start, its flow felt obvious to me. But when I looked at analyses done by other team members, their '
                'flow sometimes felt awkward and their graphs were hard to read, and I realized my own analysis '
                'could look the same to others. So I added a question and a reason to each tab and turned the '
                'numbers into plain words. I learned that one definition can change a conclusion, that AI results '
                'must always be checked, and that a good analysis must be easy for others to follow.',
                'On the PCA tab, I tried to raise our accuracy, especially for sandals, the category our app '
                "recognised worst. I tested several ideas: changing the vote, giving each category's best PCs (found "
                'with t-tests) more weight (a "5-check"), using only those PCs, and standardising the PCs, an idea '
                'AI suggested. Only standardising clearly helped (74.9% → 77.0%, or 77.8% with the 5-check), and '
                'sandals stayed near 60%. The reason was that sandals are mostly mistaken for slippers: their open '
                'straps and holes live in small PCs that the distance hardly hears, and even at the best K about '
                "half of a sandal's detail is lost. So the limit was in the 64 × 64 grayscale images, not in the "
                'voting rule. AI was very useful for coding and testing these ideas quickly, but it sometimes '
                'misunderstood my requests or explained things too technically, so I had to check every result. I '
                'learned to keep asking why a result came out that way instead of just trying another '
                'method.<br><br>Data 2 was harder. Our first idea was to use the one-year exit rate of new LCC '
                'routes to find which routes help LCCs survive. But we forgot to separate seasonal routes, which fly '
                'only in some months, from routes that really stopped, so our conclusions were wrong and we had to '
                'find a new direction. AI also made mistakes here. It sometimes wrote explanations it had not '
                'checked in our data, or drew conclusions from only one or two years, and I had to stop it and ask '
                'for proof each time. We re-analysed the data and found something we could defend: Korean '
                'full-service airlines keep almost the same flights to the Americas all year because transfer '
                'passengers rise when local passengers fall, and this holds in every year from 2018 to 2025. Getting '
                'there after the first idea failed was the most rewarding part of the project. The biggest lesson '
                'was that AI is fast but not reliable on its own: every number has to be checked against the data, '
                'and we should only show an analysis when we can say why it matters.',
                'I relied on AI a lot for the analysis in this project. It let me run calculations quickly and '
                'compare different ways of analyzing the same question, and it pointed out logical gaps when I tried '
                'to connect the results into one story. But the more results piled up, the harder it became to pull '
                "them together into a single insight. I had to accept that I couldn't use everything, and that an "
                "analysis that didn't fit the flow had to go, even when it felt like a waste. Visualization had its "
                'own problem. Results and graphs that felt connected to me, because I had done the analysis, looked '
                'full of logical jumps to someone seeing them for the first time. What helped most was explaining my '
                "analysis to a teammate who hadn't worked on it and listening to their feedback, and based on that I "
                'rebuilt almost every screen. I had packed several pieces of information into one graph to cut down '
                'the number of graphs, but was told it was hard to follow, so I split them up again. I first showed '
                'contributions as a percentage of the narrowed gap, but people said they had to do another '
                'calculation in their heads, so I switched everything to a single unit that makes sense at first '
                'glance. While polishing the explanations, I even found that I had misunderstood a measure I had '
                'created myself. Through all this, I realized how easily a graph can be read differently from what I '
                'intended and end up passing on distorted information. There were practical mistakes too: when '
                'linking Google Drive and Colab, I kept uploading files into a subfolder of the shared folder, so '
                "Colab couldn't find them, and I made this mistake several times.<br><br>The biggest lesson from "
                'this project is that a visualization has to make sense to someone who knows nothing about the '
                'analysis, and that getting there takes countless rounds of revision and thought. Good analysis '
                'means linking one question to one graph and one conclusion so that a first-time reader can follow, '
                'rather than showing as many results as possible. The other big lesson was about how I use AI. I '
                'used to take AI output more or less at face value, but in this project I kept reviewing its answers '
                'until I actually understood them. Along the way I got better at checking what a result really '
                'measures before trusting it, making sure the numbers add up, and thinking ahead about how someone '
                'else will read a graph. If I simply follow the analysis AI suggests, it ends up driving the work, '
                'and I get plenty of results but no story. I need to set the questions and the direction myself, and '
                'use AI as a tool to calculate and check along the way.',
                'Compared to Project 2, I used AI to deepen our PCA analysis—exploring how individual PCs separate '
                'shoe categories, testing weighted distance methods, and building clearer visuals to explain how and '
                'why PCA works. AI also helped me port the R Shiny app to Streamlit and manage our Git repository. '
                'While it occasionally overcomplicated layouts or missed R-to-Python library differences, refining '
                'its output gave me a much clearer grasp of what separates strong, question-driven analysis from '
                "superficial results while keeping our team's scope focused."]})

AI_CONTRIBUTION = pd.DataFrame({'Member': ['박선우', '송현정', '한우영', '신유진', 'Florian Urthaler'],
 'Contribution': ['I was primarily responsible for the emotion analysis section of the Data1 tab. I used external '
                  'resources to extract emotion-related keywords and created the emotion dataset through a process '
                  'of refinement and adjustment. I then analyzed this data to identify key insights related to '
                  'emotions. I was also responsible for implementing the song recommendation feature, which '
                  'recommends songs when users choose a Billboard song. Additionally, I participated in discussions '
                  'about revisions to the PCA section.',
                  'I restructured the PCA tab into an insight-driven flow (question &gt; answer &gt; graphs &gt; '
                  'what we learned) and analyzed why only boots were classified well, using score maps, difference '
                  'images, t-statistics and a confusion matrix. I compared ways to improve classification by '
                  'leave-one-out accuracy, added the photo upload tab and cached the results to speed up the app. In '
                  'Data 2, I designed the research question and the flow of tabs 1–5, wrote the preprocessing '
                  'script, and built the supply-response scatter plot (tab 2), checked the results three ways (tab '
                  '4) and wrote the key insight with actions for airlines (tab 5). Finally, I merged the code of '
                  'each tab (PCA, Data 1 and Data 2) into one app and gave all tabs the same layout and design.',
                  'I collected the Melon year-end chart lyrics for 2014–2025 (12 years, 1,200 songs) by web crawling,'
                  'and deployed the Streamlit version of our app on Streamlit Community Cloud through my GitHub repository. '
                  'On the PCA tab, I worked with 송현정: I came up with ways to improve classification accuracy and applied them,'
                  'filled in parts where the explanations were missing, renewed the UI and reorganised the content into clearer tabs, '
                  'and looked for insights. For Data 2, I collected the Incheon Airport flight data for 2019–2025 and organised it'
                  'into a CSV file. With 송현정, I worked out the topic of Data 2 and built the story and presentation flow,'
                  'then made visualisations that fit the content of each tab and wrote the explanations for them.',
                  'I collected the Data 1 lyrics, extending the Melon year-end chart lyrics from 11 to 20 years '
                  'through web crawling and newly collecting 20 years of Billboard lyrics. I was responsible for the '
                  'scene analysis: I found the scenes in lyrics with an NMF topic model, designed an analysis that '
                  "splits how much closer K-pop's emotions got to pop songs into four factors, checked the results "
                  'in several ways, and drew the scene-side insights. I also designed how recommendation feature 1 '
                  'picks songs, and designed and built its screen layout myself so it works like a real service. In '
                  'the app, I built the scene analysis pages and added navigation such as a subtopic menu and '
                  'appendix buttons. Throughout the project, I kept revising my analysis, explanations and graphs '
                  "based on my teammates' feedback until they could be understood at a glance.",
                  'Expanded the PCA tab (category-separability visuals and classification tests), ported the R Shiny '
                  "app to Streamlit, managed the Git repository, and helped keep the team's analytical scope "
                  'aligned.']})

with st.container(border=True):
    card_header("Ethics Statement")
    st.write("We understand the rules on data and AI use for this project, including following the license and privacy "
             "rules of every dataset we used, understanding all of our code, and knowing that presenting AI output as our "
             "own work may be academic misconduct. We certify that we have followed all of them. Any violation is our "
             "responsibility, and we agree to receive an F in this course if we have not.")
    md("<p><b>Signed: 박선우, 송현정, 한우영, 신유진, Florian Urthaler</b></p>")

for title, df in [("What AI Did and What We Did", AI_TABLE), ("Reflections", AI_REFLECTION),
                  ("Contributions", AI_CONTRIBUTION)]:
    with st.container(border=True):
        card_header(title)
        html_table(df, escape=False)
