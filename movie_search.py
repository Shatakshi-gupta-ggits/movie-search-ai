"""
🎬 Cinematic Semantic Search
Uses Ollama (bge-large for embeddings + llama3:70b / mistral for explanations)
pip install ollama numpy pandas scikit-learn
"""

import json
import numpy as np
import pandas as pd
import ollama
from sklearn.metrics.pairwise import cosine_similarity
import time

# ─────────────────────────────────────────────
# 1. MOVIE DATA — 200 movies
# ─────────────────────────────────────────────
MOVIES_RAW = [
    {"title": "Inception", "year": 2010, "genre": ["Sci-Fi", "Thriller"], "director": "Christopher Nolan", "rating": 8.8, "plot": "A thief who steals corporate secrets through dream-sharing technology is given the task of planting an idea in a CEO's mind. Explores dreams within dreams and reality."},
    {"title": "The Matrix", "year": 1999, "genre": ["Sci-Fi", "Action"], "director": "Wachowski Sisters", "rating": 8.7, "plot": "A computer hacker discovers reality is a simulation controlled by machines. He joins rebels to fight for human freedom against artificial intelligence."},
    {"title": "Interstellar", "year": 2014, "genre": ["Sci-Fi", "Drama"], "director": "Christopher Nolan", "rating": 8.6, "plot": "Earth is dying, a team travels through a wormhole to find a new habitable planet. Explores time dilation, love transcending dimensions, and sacrifice."},
    {"title": "The Prestige", "year": 2006, "genre": ["Drama", "Mystery"], "director": "Christopher Nolan", "rating": 8.5, "plot": "Two rival magicians in Victorian London engage in a bitter feud to create the ultimate illusion. Their obsession leads to sacrifice and dark secrets."},
    {"title": "The Dark Knight", "year": 2008, "genre": ["Action", "Crime"], "director": "Christopher Nolan", "rating": 9.0, "plot": "Batman faces the Joker, a criminal mastermind who wants to plunge Gotham into chaos. Explores moral ambiguity, order versus anarchy, and sacrifice."},
    {"title": "Memento", "year": 2000, "genre": ["Mystery", "Thriller"], "director": "Christopher Nolan", "rating": 8.4, "plot": "A man with short-term memory loss uses tattoos and notes to find his wife's killer. Told in reverse chronological order, exploring memory and truth."},
    {"title": "Toy Story", "year": 1995, "genre": ["Animation", "Family"], "director": "John Lasseter", "rating": 8.3, "plot": "A cowboy doll feels threatened when a new space toy arrives. They must work together after being separated from their owner, learning friendship."},
    {"title": "Finding Nemo", "year": 2003, "genre": ["Animation", "Family"], "director": "Andrew Stanton", "rating": 8.1, "plot": "A clownfish crosses the ocean to rescue his son from a dentist's tank. He overcomes his fears with help from a forgetful blue tang fish."},
    {"title": "The Godfather", "year": 1972, "genre": ["Crime", "Drama"], "director": "Francis Ford Coppola", "rating": 9.2, "plot": "The aging head of a crime family transfers power to his reluctant son. Explores loyalty, power, family, and the American dream corrupted."},
    {"title": "The Shawshank Redemption", "year": 1994, "genre": ["Drama"], "director": "Frank Darabont", "rating": 9.3, "plot": "Two imprisoned men form a deep friendship over decades. One man's quiet perseverance and hope inspire others in the face of institutional injustice."},
    {"title": "Pulp Fiction", "year": 1994, "genre": ["Crime", "Drama"], "director": "Quentin Tarantino", "rating": 8.9, "plot": "Interconnected stories of crime in Los Angeles involving hitmen, a boxer, and a gangster's wife. Non-linear storytelling with sharp dialogue."},
    {"title": "Fight Club", "year": 1999, "genre": ["Drama", "Thriller"], "director": "David Fincher", "rating": 8.8, "plot": "An insomniac office worker forms an underground fight club with a soap salesman. Questions consumerism, masculinity, and identity in modern society."},
    {"title": "Forrest Gump", "year": 1994, "genre": ["Drama", "Romance"], "director": "Robert Zemeckis", "rating": 8.8, "plot": "A slow-witted but kind-hearted man witnesses key historical events of the 20th century. His simple philosophy and love for Jenny define his journey."},
    {"title": "The Silence of the Lambs", "year": 1991, "genre": ["Thriller", "Crime"], "director": "Jonathan Demme", "rating": 8.6, "plot": "An FBI trainee seeks help from a brilliant cannibalistic psychiatrist to catch a serial killer. A battle of wits and psychology ensues."},
    {"title": "Schindler's List", "year": 1993, "genre": ["Drama", "History"], "director": "Steven Spielberg", "rating": 9.0, "plot": "A German businessman saves over a thousand Jewish refugees during the Holocaust. A devastating portrayal of genocide and one man's moral awakening."},
    {"title": "Goodfellas", "year": 1990, "genre": ["Crime", "Biography"], "director": "Martin Scorsese", "rating": 8.7, "plot": "A young man rises through the ranks of the mob only to see it crumble around him. Fast-paced, stylish, and brutal portrait of mafia life."},
    {"title": "The Lord of the Rings: The Fellowship of the Ring", "year": 2001, "genre": ["Fantasy", "Adventure"], "director": "Peter Jackson", "rating": 8.8, "plot": "A hobbit and companions embark on a quest to destroy a powerful ring. Epic world-building, friendship, and the burden of great power."},
    {"title": "Avatar", "year": 2009, "genre": ["Sci-Fi", "Action"], "director": "James Cameron", "rating": 7.8, "plot": "A paraplegic marine is sent to an alien moon where he falls in love with a native and defects to protect her tribe from corporate exploitation."},
    {"title": "Titanic", "year": 1997, "genre": ["Romance", "Drama"], "director": "James Cameron", "rating": 7.9, "plot": "A young socialite and a penniless artist fall in love aboard the ill-fated RMS Titanic, a ship destined to sink on its maiden voyage."},
    {"title": "Gladiator", "year": 2000, "genre": ["Action", "Drama"], "director": "Ridley Scott", "rating": 8.5, "plot": "A Roman general is betrayed and enslaved, becoming a gladiator who seeks revenge against the corrupt emperor who murdered his family."},
    {"title": "The Lion King", "year": 1994, "genre": ["Animation", "Drama"], "director": "Roger Allers", "rating": 8.5, "plot": "A lion cub flees after his father is murdered by his scheming uncle. He must overcome guilt and reclaim his kingdom as an adult."},
    {"title": "Spirited Away", "year": 2001, "genre": ["Animation", "Fantasy"], "director": "Hayao Miyazaki", "rating": 8.6, "plot": "A young girl enters a spirit world when her parents are transformed into pigs. She works in a bathhouse to save her family and find her way home."},
    {"title": "Princess Mononoke", "year": 1997, "genre": ["Animation", "Fantasy"], "director": "Hayao Miyazaki", "rating": 8.4, "plot": "A prince cursed by a demon must mediate war between forest gods and an iron-mining town. A complex meditation on industry versus nature."},
    {"title": "Parasite", "year": 2019, "genre": ["Drama", "Thriller"], "director": "Bong Joon-ho", "rating": 8.6, "plot": "A poor family infiltrates a wealthy household by posing as unrelated professionals. A dark satire on class inequality with shocking twists."},
    {"title": "Joker", "year": 2019, "genre": ["Drama", "Crime"], "director": "Todd Phillips", "rating": 8.4, "plot": "A failed comedian in Gotham's crime-ridden streets slowly descends into madness and becomes the Joker. A gritty psychological character study."},
    {"title": "Avengers: Endgame", "year": 2019, "genre": ["Action", "Sci-Fi"], "director": "Russo Brothers", "rating": 8.4, "plot": "The surviving Avengers mount a time-travel mission to undo the snap that wiped out half of all life. A massive, emotional superhero conclusion."},
    {"title": "Spider-Man: Into the Spider-Verse", "year": 2018, "genre": ["Animation", "Action"], "director": "Bob Persichetti", "rating": 8.4, "plot": "A teenager from Brooklyn discovers he's been bitten by a radioactive spider and must team up with Spider-Men from alternate dimensions."},
    {"title": "Mad Max: Fury Road", "year": 2015, "genre": ["Action", "Sci-Fi"], "director": "George Miller", "rating": 8.1, "plot": "In a post-apocalyptic wasteland, a woman leads a rebellion against a tyrannical warlord while a wanderer helps her escape. Pure kinetic cinema."},
    {"title": "Get Out", "year": 2017, "genre": ["Horror", "Thriller"], "director": "Jordan Peele", "rating": 7.7, "plot": "A Black man visits his white girlfriend's family and discovers a sinister conspiracy. A razor-sharp horror satire about racism in liberal America."},
    {"title": "Hereditary", "year": 2018, "genre": ["Horror", "Drama"], "director": "Ari Aster", "rating": 7.3, "plot": "After a grandmother's death, a family unravels disturbing secrets. A deeply unsettling horror film about grief, family trauma, and demonic inheritance."},
    {"title": "Midsommar", "year": 2019, "genre": ["Horror", "Mystery"], "director": "Ari Aster", "rating": 7.1, "plot": "A grieving couple travels to a Swedish midsummer festival that turns violent and cultish. Daylight horror with surreal folk rituals."},
    {"title": "La La Land", "year": 2016, "genre": ["Romance", "Musical"], "director": "Damien Chazelle", "rating": 8.0, "plot": "A jazz musician and an aspiring actress fall in love in Los Angeles. A bittersweet musical about dreams, compromise, and the cost of ambition."},
    {"title": "Whiplash", "year": 2014, "genre": ["Drama", "Music"], "director": "Damien Chazelle", "rating": 8.5, "plot": "An ambitious young drummer endures brutal abuse from his demanding music teacher. A relentless exploration of obsession and artistic greatness."},
    {"title": "1917", "year": 2019, "genre": ["War", "Drama"], "director": "Sam Mendes", "rating": 8.3, "plot": "Two British soldiers must cross enemy territory to deliver a message that could save 1600 lives. Filmed as one continuous shot."},
    {"title": "Dunkirk", "year": 2017, "genre": ["War", "Drama"], "director": "Christopher Nolan", "rating": 7.9, "plot": "The miraculous evacuation of Allied soldiers from Dunkirk in WWII, told through three perspectives across land, sea, and air."},
    {"title": "Saving Private Ryan", "year": 1998, "genre": ["War", "Drama"], "director": "Steven Spielberg", "rating": 8.6, "plot": "After D-Day, a squad of soldiers is sent deep behind enemy lines to find and bring home a paratrooper whose brothers have been killed in action."},
    {"title": "Apocalypse Now", "year": 1979, "genre": ["War", "Drama"], "director": "Francis Ford Coppola", "rating": 8.4, "plot": "A special ops captain journeys up a river into Cambodia to terminate a rogue colonel. A hallucinatory descent into the heart of darkness."},
    {"title": "Full Metal Jacket", "year": 1987, "genre": ["War", "Drama"], "director": "Stanley Kubrick", "rating": 8.3, "plot": "A platoon of marines endure brutal boot camp training and the horrors of the Vietnam War. A searing indictment of dehumanization through war."},
    {"title": "A Clockwork Orange", "year": 1971, "genre": ["Crime", "Sci-Fi"], "director": "Stanley Kubrick", "rating": 8.3, "plot": "A violent criminal is conditioned to reject violence in a dystopian future. Provocative exploration of free will, morality, and state control."},
    {"title": "2001: A Space Odyssey", "year": 1968, "genre": ["Sci-Fi", "Mystery"], "director": "Stanley Kubrick", "rating": 8.3, "plot": "A voyage to Jupiter goes wrong when the ship's AI turns hostile. A philosophical meditation on human evolution, technology, and cosmic mystery."},
    {"title": "Dr. Strangelove", "year": 1964, "genre": ["Comedy", "Drama"], "director": "Stanley Kubrick", "rating": 8.4, "plot": "A rogue US general launches a nuclear attack on the Soviets. A darkly comic masterpiece satirizing Cold War military and political insanity."},
    {"title": "The Shining", "year": 1980, "genre": ["Horror", "Drama"], "director": "Stanley Kubrick", "rating": 8.4, "plot": "A writer becomes the winter caretaker of an isolated hotel and slowly descends into madness. Psychological horror with supernatural elements."},
    {"title": "Eyes Wide Shut", "year": 1999, "genre": ["Drama", "Mystery"], "director": "Stanley Kubrick", "rating": 7.5, "plot": "A doctor is consumed by jealousy after his wife confesses to fantasies, leading him into an underworld of secret erotic rituals."},
    {"title": "Blade Runner 2049", "year": 2017, "genre": ["Sci-Fi", "Drama"], "director": "Denis Villeneuve", "rating": 8.0, "plot": "A young blade runner uncovers a long-buried secret that could plunge society into chaos. A visually stunning meditation on identity and humanity."},
    {"title": "Arrival", "year": 2016, "genre": ["Sci-Fi", "Drama"], "director": "Denis Villeneuve", "rating": 7.9, "plot": "A linguist is recruited to communicate with alien visitors. Her understanding of language begins to alter her perception of time itself."},
    {"title": "Dune", "year": 2021, "genre": ["Sci-Fi", "Adventure"], "director": "Denis Villeneuve", "rating": 8.0, "plot": "A noble family is betrayed after being sent to a desert planet with precious resources. A young heir must navigate prophecy, war, and destiny."},
    {"title": "Prisoners", "year": 2013, "genre": ["Crime", "Thriller"], "director": "Denis Villeneuve", "rating": 8.1, "plot": "When two girls go missing, their desperate father takes matters into his own hands. A tense thriller about grief, morality, and justice."},
    {"title": "Sicario", "year": 2015, "genre": ["Crime", "Thriller"], "director": "Denis Villeneuve", "rating": 7.6, "plot": "An idealistic FBI agent is enlisted by a mysterious government task force to take down a drug cartel. Murky world of moral compromise."},
    {"title": "No Country for Old Men", "year": 2007, "genre": ["Crime", "Thriller"], "director": "Coen Brothers", "rating": 8.1, "plot": "A hunter stumbles upon a drug deal gone wrong and keeps the money. A relentless killer tracks him across the Texas plains."},
    {"title": "Fargo", "year": 1996, "genre": ["Crime", "Drama"], "director": "Coen Brothers", "rating": 8.1, "plot": "A hapless car salesman hires two criminals to kidnap his wife. A pregnant sheriff investigates a series of escalating murders in Minnesota."},
    {"title": "The Big Lebowski", "year": 1998, "genre": ["Comedy", "Crime"], "director": "Coen Brothers", "rating": 8.1, "plot": "A lazy slacker is mistaken for a millionaire and drawn into a convoluted kidnapping plot. A cult classic full of eccentric characters."},
    {"title": "Burn After Reading", "year": 2008, "genre": ["Comedy", "Crime"], "director": "Coen Brothers", "rating": 7.0, "plot": "A disc with sensitive CIA information falls into the hands of two dim-witted gym employees. Mistaken identity and comic chaos ensue."},
    {"title": "True Grit", "year": 2010, "genre": ["Western", "Adventure"], "director": "Coen Brothers", "rating": 7.6, "plot": "A tough 14-year-old girl hires a grizzled marshal to track down her father's killer. A Western classic with grit and dry humor."},
    {"title": "There Will Be Blood", "year": 2007, "genre": ["Drama", "History"], "director": "Paul Thomas Anderson", "rating": 8.2, "plot": "An oil prospector becomes consumed by greed and ruthlessness in early 20th century California. A Shakespearean portrait of ambition and madness."},
    {"title": "Magnolia", "year": 1999, "genre": ["Drama"], "director": "Paul Thomas Anderson", "rating": 8.0, "plot": "Multiple characters in the San Fernando Valley experience moments of crisis, forgiveness, and strange coincidence on a single rainy day."},
    {"title": "Boogie Nights", "year": 1997, "genre": ["Drama"], "director": "Paul Thomas Anderson", "rating": 7.9, "plot": "A young man with a special talent is discovered by a porn producer in the 1970s. A sprawling portrait of ambition, family, and the adult industry."},
    {"title": "Phantom Thread", "year": 2017, "genre": ["Drama", "Romance"], "director": "Paul Thomas Anderson", "rating": 7.5, "plot": "A renowned fashion designer falls for a quiet young woman who upends his meticulous world. A power struggle wrapped in obsessive romance."},
    {"title": "Requiem for a Dream", "year": 2000, "genre": ["Drama"], "director": "Darren Aronofsky", "rating": 8.3, "plot": "Four individuals in Brooklyn spiral into drug addiction. Each chase for their dream destroys them in harrowing, unforgettable ways."},
    {"title": "Black Swan", "year": 2010, "genre": ["Drama", "Thriller"], "director": "Darren Aronofsky", "rating": 8.0, "plot": "A ballet dancer's obsession with perfection and rivalry with a new dancer causes a breakdown between reality and delusion."},
    {"title": "Pi", "year": 1998, "genre": ["Sci-Fi", "Thriller"], "director": "Darren Aronofsky", "rating": 7.4, "plot": "A mathematician obsessively searches for a number that will unlock the universal patterns in nature. Paranoia and genius collide."},
    {"title": "The Wrestler", "year": 2008, "genre": ["Drama", "Sport"], "director": "Darren Aronofsky", "rating": 7.9, "plot": "An aging professional wrestler faces health problems and estrangement from his daughter while struggling to find meaning outside the ring."},
    {"title": "Mother!", "year": 2017, "genre": ["Drama", "Horror"], "director": "Darren Aronofsky", "rating": 6.6, "plot": "A couple's serene home is invaded by an adoring fan and his wife. A surreal biblical allegory that escalates to pure chaos."},
    {"title": "Eternal Sunshine of the Spotless Mind", "year": 2004, "genre": ["Romance", "Sci-Fi"], "director": "Michel Gondry", "rating": 8.3, "plot": "After a painful breakup, a man undergoes a procedure to erase memories of his ex-girlfriend. Reveals the irreplaceable value of painful love."},
    {"title": "Being John Malkovich", "year": 1999, "genre": ["Comedy", "Drama"], "director": "Spike Jonze", "rating": 7.8, "plot": "A puppeteer discovers a portal into the mind of actor John Malkovich. Brilliant dark comedy about identity, desire, and obsession."},
    {"title": "Her", "year": 2013, "genre": ["Romance", "Sci-Fi"], "director": "Spike Jonze", "rating": 8.0, "plot": "A lonely writer falls in love with an AI operating system. A tender exploration of intimacy, connection, and what it means to be human."},
    {"title": "Adaptation", "year": 2002, "genre": ["Comedy", "Drama"], "director": "Spike Jonze", "rating": 7.7, "plot": "A screenwriter struggles to adapt an unfilmable book while his twin brother effortlessly writes a formulaic thriller. Meta and brilliant."},
    {"title": "The Truman Show", "year": 1998, "genre": ["Drama", "Sci-Fi"], "director": "Peter Weir", "rating": 8.1, "plot": "A man slowly realizes his entire life has been a live TV show. A prescient satire about reality television, surveillance, and authenticity."},
    {"title": "American Beauty", "year": 1999, "genre": ["Drama"], "director": "Sam Mendes", "rating": 8.3, "plot": "A suburban husband has a midlife crisis and becomes infatuated with his daughter's friend. A meditation on beauty hidden in ordinary American life."},
    {"title": "Road to Perdition", "year": 2002, "genre": ["Crime", "Drama"], "director": "Sam Mendes", "rating": 7.7, "plot": "A mob enforcer and his son go on the run after witnessing a murder by the mob boss's son. A gorgeous, rain-soaked crime drama."},
    {"title": "American History X", "year": 1998, "genre": ["Drama", "Crime"], "director": "Tony Kaye", "rating": 8.5, "plot": "A reformed neo-Nazi tries to prevent his younger brother from following the same hateful path. A powerful story of redemption and consequence."},
    {"title": "Training Day", "year": 2001, "genre": ["Crime", "Drama"], "director": "Antoine Fuqua", "rating": 7.7, "plot": "A rookie cop spends a day with a corrupt narcotics detective. Denzel Washington's volcanic performance defines the film's moral ambiguity."},
    {"title": "Se7en", "year": 1995, "genre": ["Crime", "Thriller"], "director": "David Fincher", "rating": 8.6, "plot": "Two detectives hunt a serial killer who models murders after the seven deadly sins. Dark, relentless, and ending in utter despair."},
    {"title": "Gone Girl", "year": 2014, "genre": ["Thriller", "Mystery"], "director": "David Fincher", "rating": 8.1, "plot": "On their fifth anniversary, a husband's wife disappears. What follows reveals shocking truths about marriage, media, and manipulation."},
    {"title": "Zodiac", "year": 2007, "genre": ["Crime", "Mystery"], "director": "David Fincher", "rating": 7.7, "plot": "A cartoonist becomes obsessed with uncovering the identity of the Zodiac killer. A procedural that shows obsession consuming lives."},
    {"title": "The Social Network", "year": 2010, "genre": ["Drama", "Biography"], "director": "David Fincher", "rating": 7.7, "plot": "Mark Zuckerberg and the founding of Facebook, told through a lawsuit involving betrayed co-founders. About ambition, loneliness, and betrayal."},
    {"title": "Once Upon a Time in Hollywood", "year": 2019, "genre": ["Drama", "Comedy"], "director": "Quentin Tarantino", "rating": 7.6, "plot": "An aging actor and his stunt double navigate the changing landscape of 1960s Hollywood. A love letter to a vanishing era of cinema."},
    {"title": "Django Unchained", "year": 2012, "genre": ["Western", "Drama"], "director": "Quentin Tarantino", "rating": 8.4, "plot": "A freed slave teams with a bounty hunter to rescue his wife from a plantation. Bold, bloody, and brilliantly crafted revenge fantasy."},
    {"title": "Inglourious Basterds", "year": 2009, "genre": ["War", "Drama"], "director": "Quentin Tarantino", "rating": 8.3, "plot": "A Jewish-American guerrilla team and a cinema owner plot to assassinate Nazi leadership in occupied France. History rewritten with style."},
    {"title": "Kill Bill: Volume 1", "year": 2003, "genre": ["Action", "Thriller"], "director": "Quentin Tarantino", "rating": 8.2, "plot": "An assassin wakes from a coma and seeks revenge against those who tried to kill her. A hyper-stylized martial arts and revenge epic."},
    {"title": "Reservoir Dogs", "year": 1992, "genre": ["Crime", "Thriller"], "director": "Quentin Tarantino", "rating": 8.3, "plot": "The aftermath of a diamond heist gone wrong. Six criminals try to figure out who the police informant is among them."},
    {"title": "Oldboy", "year": 2003, "genre": ["Mystery", "Thriller"], "director": "Park Chan-wook", "rating": 8.4, "plot": "A man is imprisoned for 15 years with no explanation, then suddenly released. He hunts for the truth, uncovering a devastating secret."},
    {"title": "The Handmaiden", "year": 2016, "genre": ["Drama", "Thriller"], "director": "Park Chan-wook", "rating": 8.1, "plot": "A con man recruits a pickpocket to pose as handmaiden to a Japanese heiress. Multiple perspectives reveal a web of deception and desire."},
    {"title": "Sympathy for Mr. Vengeance", "year": 2002, "genre": ["Crime", "Drama"], "director": "Park Chan-wook", "rating": 7.6, "plot": "A deaf mute tries to fund his sister's kidney transplant through a kidnapping that spirals tragically. First in Vengeance trilogy."},
    {"title": "Burning", "year": 2018, "genre": ["Mystery", "Drama"], "director": "Lee Chang-dong", "rating": 7.5, "plot": "A young man suspects a wealthy acquaintance is a serial killer after a woman they both know disappears. A slow-burning thriller about inequality."},
    {"title": "Drive", "year": 2011, "genre": ["Crime", "Drama"], "director": "Nicolas Winding Refn", "rating": 7.8, "plot": "A Hollywood stuntman moonlights as a getaway driver and falls for a neighbor. A stylish neo-noir built on silence, violence, and synthwave."},
    {"title": "Only God Forgives", "year": 2013, "genre": ["Crime", "Thriller"], "director": "Nicolas Winding Refn", "rating": 5.7, "plot": "A drug smuggler in Bangkok seeks revenge after his brother's murder. Minimal dialogue, brutal violence, and surreal imagery."},
    {"title": "Neon Genesis Evangelion: The End of Evangelion", "year": 1997, "genre": ["Animation", "Sci-Fi"], "director": "Hideaki Anno", "rating": 8.2, "plot": "NERV faces an attack from its own organization as the teenage pilots must face the merging of all human consciousness. Psychologically devastating."},
    {"title": "Akira", "year": 1988, "genre": ["Animation", "Sci-Fi"], "director": "Katsuhiro Otomo", "rating": 8.0, "plot": "A biker gang leader tries to save his friend from a military conspiracy in Neo-Tokyo. Groundbreaking cyberpunk animation that defined a genre."},
    {"title": "Ghost in the Shell", "year": 1995, "genre": ["Animation", "Sci-Fi"], "director": "Mamoru Oshii", "rating": 8.0, "plot": "A cyborg police officer hunts a mysterious hacker in a cyberpunk future while questioning what defines humanity and consciousness."},
    {"title": "Howl's Moving Castle", "year": 2004, "genre": ["Animation", "Fantasy"], "director": "Hayao Miyazaki", "rating": 8.2, "plot": "A young woman cursed to be old falls in love with a vain wizard who lives in a moving castle. War and enchantment intertwine."},
    {"title": "My Neighbor Totoro", "year": 1988, "genre": ["Animation", "Family"], "director": "Hayao Miyazaki", "rating": 8.1, "plot": "Two young sisters move to the countryside and befriend a large magical forest spirit named Totoro. A gentle, joyful celebration of childhood."},
    {"title": "Grave of the Fireflies", "year": 1988, "genre": ["Animation", "War"], "director": "Isao Takahata", "rating": 8.5, "plot": "Two siblings struggle to survive in Japan during WWII after losing their mother in a bombing. One of the most heartbreaking films ever made."},
    {"title": "Princess Kaguya", "year": 2013, "genre": ["Animation", "Drama"], "director": "Isao Takahata", "rating": 8.1, "plot": "A bamboo cutter finds a tiny girl who grows rapidly and is courted by noble suitors. A heartbreaking meditation on life, desire, and sacrifice."},
    {"title": "Wolf Children", "year": 2012, "genre": ["Animation", "Drama"], "director": "Mamoru Hosoda", "rating": 7.9, "plot": "A woman falls for a wolf-man and raises their two half-wolf children alone after his death. A beautiful story of motherhood and belonging."},
    {"title": "Your Name", "year": 2016, "genre": ["Animation", "Romance"], "director": "Makoto Shinkai", "rating": 8.4, "plot": "Two teenagers from different places discover they have been body-swapping. When one is in danger, the other races to save them across time."},
    {"title": "A Silent Voice", "year": 2016, "genre": ["Animation", "Drama"], "director": "Naoko Yamada", "rating": 8.1, "plot": "A former bully seeks redemption by reconnecting with the deaf girl he used to torment in elementary school. A tearful look at guilt and forgiveness."},
    {"title": "Weathering with You", "year": 2019, "genre": ["Animation", "Romance"], "director": "Makoto Shinkai", "rating": 7.5, "plot": "A runaway boy meets a girl who has the power to stop rain. Their love is put to the test when her power has a catastrophic price."},
    {"title": "Demon Slayer: Mugen Train", "year": 2020, "genre": ["Animation", "Action"], "director": "Haruo Sotozaki", "rating": 7.8, "plot": "Tanjiro and his friends board a mysterious train to hunt a demon responsible for countless deaths. The most emotionally powerful arc of the series."},
    {"title": "One Piece Film: Red", "year": 2022, "genre": ["Animation", "Action"], "director": "Goro Taniguchi", "rating": 7.3, "plot": "The Straw Hats attend a concert by the world's most beloved singer, Uta. Her secret identity ties her to Shanks in an explosive revelation."},
    {"title": "Jujutsu Kaisen 0", "year": 2021, "genre": ["Animation", "Action"], "director": "Sunghoo Park", "rating": 7.7, "plot": "A boy possessing a cursed spirit enrolls at a school for exorcists. His dark power and a villainous sorcerer's plan collide dramatically."},
    {"title": "Ratatouille", "year": 2007, "genre": ["Animation", "Family"], "director": "Brad Bird", "rating": 8.1, "plot": "A rat with a gifted palate secretly guides an unskilled chef through his restaurant. Celebrates artistry and the unlikely origins of passion."},
    {"title": "WALL-E", "year": 2008, "genre": ["Animation", "Sci-Fi"], "director": "Andrew Stanton", "rating": 8.4, "plot": "A small waste-collecting robot falls in love and follows his beloved into space. Tender love story wrapped in commentary on consumerism."},
    {"title": "Up", "year": 2009, "genre": ["Animation", "Adventure"], "director": "Pete Docter", "rating": 8.3, "plot": "A 78-year-old widower ties balloons to his house and flies to South America. An 8-year-old stowaway joins him for a breathtaking adventure."},
    {"title": "Inside Out", "year": 2015, "genre": ["Animation", "Drama"], "director": "Pete Docter", "rating": 8.1, "plot": "The personified emotions inside an 11-year-old girl's head manage her life during a difficult move. A brilliant map of emotional intelligence."},
    {"title": "Coco", "year": 2017, "genre": ["Animation", "Family"], "director": "Lee Unkrich", "rating": 8.4, "plot": "A boy accidentally enters the Land of the Dead during Día de los Muertos. He must uncover his family's secret to return home."},
    {"title": "Soul", "year": 2020, "genre": ["Animation", "Drama"], "director": "Pete Docter", "rating": 8.0, "plot": "A jazz musician dies and his soul tries to return to Earth. In the Great Before, he helps a reluctant soul discover her purpose."},
    {"title": "The Incredibles", "year": 2004, "genre": ["Animation", "Action"], "director": "Brad Bird", "rating": 8.0, "plot": "A superhero family forced to live as normal suburbanites is pulled back into action. A brilliant commentary on conformity and exceptionalism."},
    {"title": "Moana", "year": 2016, "genre": ["Animation", "Adventure"], "director": "Ron Clements", "rating": 7.6, "plot": "A Polynesian chief's daughter sails beyond her island's reef to save her people and restore the heart of creation. Journey of identity and courage."},
    {"title": "Encanto", "year": 2021, "genre": ["Animation", "Fantasy"], "director": "Byron Howard", "rating": 7.2, "plot": "A Colombian girl is the only member of her magical family without a gift. She must uncover the mystery of her family's fracturing miracle."},
    {"title": "Klaus", "year": 2019, "genre": ["Animation", "Family"], "director": "Sergio Pablos", "rating": 8.2, "plot": "A selfish postman forms an unlikely friendship with a toymaker in a snowbound town. A heartwarming origin story for Santa Claus."},
    {"title": "Wolfwalkers", "year": 2020, "genre": ["Animation", "Fantasy"], "director": "Tomm Moore", "rating": 8.1, "plot": "An apprentice hunter in 1650 Ireland befriends a wild girl who is part of a mysterious race of wolf shifters. Stunning hand-drawn animation."},
    {"title": "Fantastic Mr. Fox", "year": 2009, "genre": ["Animation", "Comedy"], "director": "Wes Anderson", "rating": 7.9, "plot": "A fox is forced to live underground after his habit of stealing from farms attracts the wrath of three vicious farmers. Charming stop-motion."},
    {"title": "Isle of Dogs", "year": 2018, "genre": ["Animation", "Comedy"], "director": "Wes Anderson", "rating": 7.9, "plot": "In a dystopian Japan, a boy searches a dog-trash-island for his lost dog after authorities exile all dogs. Wes Anderson's quirky masterpiece."},
    {"title": "The Grand Budapest Hotel", "year": 2014, "genre": ["Comedy", "Drama"], "director": "Wes Anderson", "rating": 8.1, "plot": "The concierge of a famous hotel and his lobby boy embark on a madcap adventure involving stolen paintings and a vast family fortune."},
    {"title": "Moonrise Kingdom", "year": 2012, "genre": ["Comedy", "Romance"], "director": "Wes Anderson", "rating": 7.8, "plot": "Two 12-year-olds fall in love and run away together on a New England island. The quirky adults try to track them down in this whimsical tale."},
    {"title": "The Royal Tenenbaums", "year": 2001, "genre": ["Comedy", "Drama"], "director": "Wes Anderson", "rating": 7.7, "plot": "A failed patriarch tries to reconnect with his estranged family of former child prodigies. Melancholic and heartfelt with deadpan humor."},
    {"title": "Rushmore", "year": 1998, "genre": ["Comedy", "Drama"], "director": "Wes Anderson", "rating": 7.6, "plot": "An eccentric student at a prestigious school competes with a middle-aged industrialist for a teacher's affections."},
    {"title": "The Life Aquatic with Steve Zissou", "year": 2004, "genre": ["Comedy", "Adventure"], "director": "Wes Anderson", "rating": 7.3, "plot": "An oceanographer sets out to document and destroy the shark that ate his partner while his supposed son joins the expedition."},
    {"title": "Asteroid City", "year": 2023, "genre": ["Comedy", "Sci-Fi"], "director": "Wes Anderson", "rating": 6.7, "plot": "Junior stargazers and their parents gather in a small desert town for a competition. Their routine is disrupted by a world-altering event."},
    {"title": "Moonfall", "year": 2022, "genre": ["Sci-Fi", "Action"], "director": "Roland Emmerich", "rating": 5.0, "plot": "A conspiracy theorist discovers the Moon is a megastructure and is knocked off orbit. A small crew races to prevent Earth's destruction."},
    {"title": "Everything Everywhere All at Once", "year": 2022, "genre": ["Sci-Fi", "Comedy"], "director": "Daniels", "rating": 7.8, "plot": "A Chinese-American laundromat owner discovers she can access alternate universe versions of herself. A multiverse epic about nihilism and love."},
    {"title": "The Whale", "year": 2022, "genre": ["Drama"], "director": "Darren Aronofsky", "rating": 7.2, "plot": "A reclusive English teacher with severe obesity attempts to reconnect with his estranged teenage daughter. An intimate portrait of guilt and grace."},
    {"title": "Aftersun", "year": 2022, "genre": ["Drama"], "director": "Charlotte Wells", "rating": 7.7, "plot": "A young woman reflects on a holiday shared with her father at a Turkish resort. Haunting and elliptical, about memory and depression."},
    {"title": "Tár", "year": 2022, "genre": ["Drama", "Music"], "director": "Todd Field", "rating": 7.4, "plot": "A fictional renowned conductor faces allegations of abuse of power that unravel her world. A complex character study of genius and hubris."},
    {"title": "The Banshees of Inisherin", "year": 2022, "genre": ["Drama", "Comedy"], "director": "Martin McDonagh", "rating": 7.7, "plot": "On a fictional Irish island, a man is devastated when his best friend suddenly ends their friendship. An absurdist fable about meaning and spite."},
    {"title": "Triangle of Sadness", "year": 2022, "genre": ["Comedy", "Drama"], "director": "Ruben Östlund", "rating": 7.3, "plot": "A fashion model couple joins a luxury cruise for the ultra-rich. Class hierarchies invert after a catastrophic event leaves them shipwrecked."},
    {"title": "The Menu", "year": 2022, "genre": ["Thriller", "Comedy"], "director": "Mark Mylod", "rating": 7.2, "plot": "A couple travels to a remote island restaurant where the eccentric celebrity chef has a shocking menu planned. Satire of food culture and elitism."},
    {"title": "Glass Onion: A Knives Out Mystery", "year": 2022, "genre": ["Comedy", "Mystery"], "director": "Rian Johnson", "rating": 7.2, "plot": "Detective Benoit Blanc is invited to a tech billionaire's Greek island party. A new murder mystery unfolds with layers of deception."},
    {"title": "Knives Out", "year": 2019, "genre": ["Comedy", "Mystery"], "director": "Rian Johnson", "rating": 7.9, "plot": "After a famous crime novelist's death, a sharp private detective investigates a greedy, dysfunctional family. A deliciously clever whodunit."},
    {"title": "The Batman", "year": 2022, "genre": ["Action", "Crime"], "director": "Matt Reeves", "rating": 7.8, "plot": "Batman investigates a serial killer targeting Gotham's elite. Year two of Bruce Wayne's vigilantism, dark and detective-focused."},
    {"title": "Doctor Strange in the Multiverse of Madness", "year": 2022, "genre": ["Action", "Sci-Fi"], "director": "Sam Raimi", "rating": 6.9, "plot": "Doctor Strange explores the multiverse to protect a girl who can travel between worlds. A horror-tinged superhero adventure."},
    {"title": "Top Gun: Maverick", "year": 2022, "genre": ["Action", "Drama"], "director": "Joseph Kosinski", "rating": 8.3, "plot": "An ace naval aviator is tasked with training elite fighter pilots for a deadly mission. Emotional, thrilling, and technically breathtaking."},
    {"title": "Elvis", "year": 2022, "genre": ["Biography", "Drama"], "director": "Baz Luhrmann", "rating": 7.3, "plot": "The life and career of rock and roll legend Elvis Presley, told through the perspective of his controlling manager Colonel Tom Parker."},
    {"title": "Babylon", "year": 2022, "genre": ["Drama", "Comedy"], "director": "Damien Chazelle", "rating": 7.1, "plot": "Hollywood's silent film era collapses into talkies, told through three interconnected lives. Chaotic, excessive, and deeply cinematic."},
    {"title": "The Fabelmans", "year": 2022, "genre": ["Drama", "Biography"], "director": "Steven Spielberg", "rating": 7.7, "plot": "A young boy discovers a painful family secret through his home movies. Spielberg's autobiographical love letter to cinema itself."},
    {"title": "Women Talking", "year": 2022, "genre": ["Drama"], "director": "Sarah Polley", "rating": 7.2, "plot": "Women from a religious colony must decide whether to stay or leave after suffering abuse. A formally rigorous film about consent and community."},
    {"title": "Oppenheimer", "year": 2023, "genre": ["Drama", "History"], "director": "Christopher Nolan", "rating": 8.9, "plot": "The story of J. Robert Oppenheimer, the theoretical physicist who directed the Manhattan Project and later faced a political tribunal."},
    {"title": "Barbie", "year": 2023, "genre": ["Comedy", "Fantasy"], "director": "Greta Gerwig", "rating": 7.0, "plot": "Barbie and Ken venture into the real world after Barbie starts having existential thoughts. A sharp feminist satire and meditation on identity."},
    {"title": "Past Lives", "year": 2023, "genre": ["Drama", "Romance"], "director": "Celine Song", "rating": 7.9, "plot": "Childhood sweethearts reunite in New York 24 years after separating. A quiet, devastating meditation on destiny, love, and the lives unlived."},
    {"title": "Killers of the Flower Moon", "year": 2023, "genre": ["Drama", "Crime"], "director": "Martin Scorsese", "rating": 7.6, "plot": "The Osage Nation is systematically murdered by white settlers after oil is discovered on their land. An epic indictment of American greed."},
    {"title": "Poor Things", "year": 2023, "genre": ["Comedy", "Sci-Fi"], "director": "Yorgos Lanthimos", "rating": 8.0, "plot": "A woman brought back to life by a surgeon explores the world free from Victorian morality. A bizarre, funny, and feminist fantasy."},
    {"title": "The Zone of Interest", "year": 2023, "genre": ["Drama", "History"], "director": "Jonathan Glazer", "rating": 7.9, "plot": "The commandant of Auschwitz and his family build an idyllic life next to the camp. Horror through radical absence of depiction."},
    {"title": "Asteroid City (2023)", "year": 2023, "genre": ["Comedy"], "director": "Wes Anderson", "rating": 6.7, "plot": "Stargazers converge in a tiny desert town while waiting for a mysterious event. Wes Anderson's most abstract meditation on grief and story."},
    {"title": "Priscilla", "year": 2023, "genre": ["Drama", "Biography"], "director": "Sofia Coppola", "rating": 6.8, "plot": "Priscilla Presley's perspective on her relationship and marriage to Elvis. A quiet, controlled look at isolation inside a golden cage."},
    {"title": "May December", "year": 2023, "genre": ["Drama", "Comedy"], "director": "Todd Haynes", "rating": 6.8, "plot": "An actress researches a woman whose relationship with a 13-year-old made her infamous. Uncomfortable, funny, and deeply unsettling."},
    {"title": "American Fiction", "year": 2023, "genre": ["Comedy", "Drama"], "director": "Cord Jefferson", "rating": 7.4, "plot": "A Black author frustrated by how Black culture is marketed writes a parody of those novels, which becomes a massive hit. A sharp satire."},
    {"title": "Society of the Snow", "year": 2023, "genre": ["Drama", "History"], "director": "J.A. Bayona", "rating": 7.9, "plot": "A Uruguayan rugby team survives a plane crash in the Andes by making unthinkable choices. A visceral survival film built on brotherhood."},
    {"title": "Saltburn", "year": 2023, "genre": ["Thriller", "Drama"], "director": "Emerald Fennell", "rating": 7.1, "plot": "A scholarship student becomes dangerously obsessed with a wealthy classmate and is invited to his family's lavish estate for the summer."},
    {"title": "Ferrari", "year": 2023, "genre": ["Drama", "Biography"], "director": "Michael Mann", "rating": 6.6, "plot": "Enzo Ferrari navigates personal crises and the treacherous 1957 Mille Miglia race. A portrait of obsession, grief, and Italian passion."},
    {"title": "Napoleon", "year": 2023, "genre": ["Drama", "History"], "director": "Ridley Scott", "rating": 6.4, "plot": "Napoleon Bonaparte's military rise and romantic obsession with Joséphine. A sweeping but divisive historical epic."},
    {"title": "Dune: Part Two", "year": 2024, "genre": ["Sci-Fi", "Adventure"], "director": "Denis Villeneuve", "rating": 8.5, "plot": "Paul Atreides unites with the Fremen to wage war against the Harkonnens. A visually stunning and politically complex continuation."},
    {"title": "Inside Out 2", "year": 2024, "genre": ["Animation", "Drama"], "director": "Kelsey Mann", "rating": 7.9, "plot": "Riley enters puberty and new emotions arrive, threatening to overwhelm Joy. A sensitive exploration of anxiety and growing up."},
    {"title": "The Substance", "year": 2024, "genre": ["Horror", "Sci-Fi"], "director": "Coralie Fargeat", "rating": 7.3, "plot": "A fading actress uses a mysterious substance to generate a younger, better version of herself. A gory body horror satire of ageism and beauty standards."},
    {"title": "Alien: Romulus", "year": 2024, "genre": ["Horror", "Sci-Fi"], "director": "Fede Álvarez", "rating": 7.3, "plot": "A group of space colonists scavenges a derelict space station and stumbles upon a terrifying discovery. A return to the franchise's horror roots."},
    {"title": "Longlegs", "year": 2024, "genre": ["Horror", "Thriller"], "director": "Oz Perkins", "rating": 6.1, "plot": "An FBI agent is on the tail of a serial killer who leaves no forensic trace. Nicolas Cage's unsettling performance anchors the film."},
    {"title": "Civil War", "year": 2024, "genre": ["Action", "Drama"], "director": "Alex Garland", "rating": 7.2, "plot": "A team of journalists travels across a war-torn America to reach Washington D.C. before it falls. A chilling portrait of conflict journalism."},
    {"title": "Furiosa: A Mad Max Saga", "year": 2024, "genre": ["Action", "Sci-Fi"], "director": "George Miller", "rating": 7.8, "plot": "The origin story of how Furiosa escaped her homeland and navigated the wasteland to earn her reputation."},
    {"title": "Kinds of Kindness", "year": 2024, "genre": ["Drama", "Comedy"], "director": "Yorgos Lanthimos", "rating": 6.5, "plot": "A triptych of stories about submission, control, and rebellion. Lanthimos at his most clinical and disturbing."},
    {"title": "Flow", "year": 2024, "genre": ["Animation", "Adventure"], "director": "Gints Zilbalodis", "rating": 8.2, "plot": "A lone cat navigates a world flooded by mysterious waters alongside unlikely animal companions. A wordless, beautiful animated film."},
    {"title": "The Wild Robot", "year": 2024, "genre": ["Animation", "Drama"], "director": "Chris Sanders", "rating": 8.0, "plot": "A robot washes ashore a wild island and raises a gosling as her own. A stunning film about nature, nurture, and belonging."},
    {"title": "Memoir of a Snail", "year": 2024, "genre": ["Animation", "Drama"], "director": "Adam Elliot", "rating": 7.5, "plot": "A melancholy woman reflects on her eccentric life and her twin brother. A deeply touching stop-motion film about loss and connection."},
    {"title": "Conclave", "year": 2024, "genre": ["Drama", "Mystery"], "director": "Edward Berger", "rating": 7.7, "plot": "The death of the Pope triggers an intense and secretive election among cardinals. A slow-burn political thriller inside the Vatican."},
    {"title": "Nosferatu", "year": 2024, "genre": ["Horror", "Drama"], "director": "Robert Eggers", "rating": 7.3, "plot": "A remake of the classic vampire tale, a young woman is haunted by a centuries-old Transylvanian vampire. Gothic and sensuous horror."},
    {"title": "Wicked", "year": 2024, "genre": ["Musical", "Fantasy"], "director": "Jon M. Chu", "rating": 7.5, "plot": "The story of the witches of Oz before Dorothy arrived. Glinda and Elphaba's unlikely friendship set against political corruption."},
    {"title": "A Complete Unknown", "year": 2024, "genre": ["Drama", "Biography"], "director": "James Mangold", "rating": 7.7, "plot": "The early years of Bob Dylan, from his arrival in New York City to his controversial electric turn at Newport 1965."},
    {"title": "Anora", "year": 2024, "genre": ["Drama", "Comedy"], "director": "Sean Baker", "rating": 8.0, "plot": "A young sex worker marries the son of a Russian oligarch, and chaos ensues when his parents fly in to annul the marriage."},
    {"title": "Emilia Pérez", "year": 2024, "genre": ["Musical", "Crime"], "director": "Jacques Audiard", "rating": 7.2, "plot": "A cartel boss asks a lawyer to help him transition to become a woman. A daring Spanish-language musical crime drama."},
    {"title": "Queer", "year": 2024, "genre": ["Drama", "Romance"], "director": "Luca Guadagnino", "rating": 6.7, "plot": "A loner American expat in 1950s Mexico City becomes obsessed with a beautiful young man. Based on William S. Burroughs."},
    {"title": "The Brutalist", "year": 2024, "genre": ["Drama", "History"], "director": "Brady Corbet", "rating": 7.9, "plot": "A visionary architect flees post-war Europe for America, where an obsessive patron commissions a monumental building. An epic about idealism."},
    {"title": "I Saw the TV Glow", "year": 2024, "genre": ["Horror", "Drama"], "director": "Jane Schoenbrun", "rating": 6.7, "plot": "Two teenagers bond over a mysterious TV show that begins to blur with their sense of reality. A dreamy transgender horror parable."},
    {"title": "Kinds of Kindness", "year": 2024, "genre": ["Drama"], "director": "Yorgos Lanthimos", "rating": 6.4, "plot": "Three stories explore control, identity, and desire. Lanthimos deconstructs power in his most experimental anthology."},
]

# Deduplicate
seen = set()
MOVIES = []
for m in MOVIES_RAW:
    if m["title"] not in seen:
        seen.add(m["title"])
        MOVIES.append(m)

print(f" Loaded {len(MOVIES)} unique movies")

# ─────────────────────────────────────────────
# 2. EMBEDDING ENGINE (bge-large via Ollama)
# ─────────────────────────────────────────────

EMBED_MODEL = "bge-large"
EXPLAIN_MODEL = "gpt-oss:120b-cloud"  

def get_embedding(text: str) -> np.ndarray | None:
    try:
        resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
        emb = np.array(resp["embedding"], dtype=np.float32)
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else emb
    except Exception as e:
        print(f" Embedding error: {e}")
        return None

def build_corpus_embeddings(movies: list[dict]) -> tuple[np.ndarray, list[dict]]:
    print(f"\n Building embeddings for {len(movies)} movies...")
    embeddings, valid_movies = [], []
    for i, m in enumerate(movies):
        text = f"{m['title']} ({m['year']}) — {m['plot']}"
        emb = get_embedding(text)
        if emb is not None:
            embeddings.append(emb)
            valid_movies.append(m)
        if (i + 1) % 20 == 0:
            print(f"  ✓ {i+1}/{len(movies)} done…")
        time.sleep(0.05)
    print(f" Embedded {len(valid_movies)} movies")
    return np.array(embeddings, dtype=np.float32), valid_movies

# ─────────────────────────────────────────────
# 3. SEMANTIC SEARCH
# ─────────────────────────────────────────────

def semantic_search(query: str, embeddings: np.ndarray, movies: list[dict], top_k: int = 5) -> list[dict]:
    q_emb = get_embedding(query)
    if q_emb is None:
        return []
    sims = cosine_similarity([q_emb], embeddings).flatten()
    top_idx = sims.argsort()[-top_k:][::-1]
    results = []
    for idx in top_idx:
        m = movies[idx].copy()
        m["score"] = float(sims[idx])
        results.append(m)
    return results

# ─────────────────────────────────────────────
# 4. AI EXPLANATION (via Ollama LLM)
# ─────────────────────────────────────────────

def explain_recommendations(query: str, results: list[dict]) -> str:
    """
    Uses the large LLM to generate a rich, personalized explanation
    of why these movies were recommended for the given query.
    """
    movie_list = "\n".join([
        f"{i+1}. {r['title']} ({r['year']}, {'/'.join(r['genre'])}, Rating: {r['rating']}/10)\n"
        f"   Plot: {r['plot']}\n"
        f"   Similarity Score: {r['score']:.3f}"
        for i, r in enumerate(results)
    ])

    prompt = f"""You are CineMatch, a brilliant film critic and recommendation AI with encyclopedic knowledge of cinema.

A user is looking for: "{query}"

I've found these top matching films using semantic vector search:

{movie_list}

Your job is to write a rich, enthusiastic, and insightful recommendation response. For each film:
- Explain WHY it's a great match for what the user is looking for (be specific about story elements, themes, mood)
- Mention what makes it special or unique
- Add a personal critic-like tone — be opinionated, passionate, and specific
- If two films share a thematic thread, point that out

Format your response with each movie as a section header like: 🎬 **1. [Title] ([Year])**
Then write 3-5 sentences of rich explanation below it.

End with a short "Curator's Pick" paragraph recommending which one to watch first and why.

Be warm, specific, and cinephile-level insightful. Avoid generic phrases like "this is a great film"."""

    print(f"\n Generating AI explanation with {EXPLAIN_MODEL}...")
    try:
        response = ollama.chat(
            model=EXPLAIN_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.8, "num_predict": 1200}
        )
        return response["message"]["content"]
    except Exception as e:
        print(f"   LLM error: {e}")
        return f"[Could not generate AI explanation: {e}]"

# ─────────────────────────────────────────────
# 5. DISPLAY HELPERS
# ─────────────────────────────────────────────

def score_label(score: float) -> str:
    if score >= 0.82:  return "🔥 Exceptional Match"
    if score >= 0.72:  return "-> Strong Match"
    if score >= 0.60:  return "○ Good Match"
    return "△ Partial Match"

def display_results(query: str, results: list[dict], explanation: str):
    W = 72
    print("\n" + "═" * W)
    print(f"  🎬  CINEMATIC SEARCH: \"{query}\"")
    print("═" * W)
    
    print(f"\n📊 TOP {len(results)} SEMANTIC MATCHES:\n")
    for i, r in enumerate(results, 1):
        genres = " · ".join(r["genre"])
        print(f"  {i}. {r['title']} ({r['year']})  [{genres}]")
        print(f"     Director: {r['director']}  |  IMDb: {r['rating']}/10")
        print(f"     Match: {score_label(r['score'])}  ({r['score']*100:.1f}%)")
        print(f"     \"{r['plot'][:90]}…\"")
        print()
    
    print("─" * W)
    print("🤖  AI EXPLANATION\n")
    print(explanation)
    print("\n" + "═" * W)


def handle_query(query: str, embeddings: np.ndarray, movies: list[dict], top_k: int = 5):
    results = semantic_search(query, embeddings, movies, top_k=top_k)
    if not results:
        print("❌ No results. Is Ollama running?")
        return
    explanation = explain_recommendations(query, results)
    display_results(query, results, explanation)


def run_search_loop(embeddings: np.ndarray, movies: list[dict]):
    print("\n" + "═" * 72)
    print("  🎬  INTERACTIVE SEARCH MODE")
    print("  Type your movie craving in plain English. Type 'quit' to exit.")
    print("═" * 72)

    while True:
        try:
            query = input("\n What kind of movie are you looking for?\n> ").strip()
            if query.lower() in ("quit", "exit", "q"):
                print("\n🎬 Happy watching!\n")
                break
            if not query:
                continue
            handle_query(query, embeddings, movies, top_k=5)
        except KeyboardInterrupt:
            print("\n\n🎬 Goodbye!\n")
            break

# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("═" * 72)
    print("  🎬  CINEMATIC SEMANTIC SEARCH")
    print("  Powered by Ollama · BGE-Large Embeddings · LLaMA 70B Explanations")
    print("═" * 72)

    # Test connection
    print("\n🔌 Testing Ollama connection...")
    try:
        test = ollama.embeddings(model=EMBED_MODEL, prompt="test")
        print(f"  ✓ {EMBED_MODEL} running — dim={len(test['embedding'])}")
    except Exception as e:
        print(f"  ❌ Error: {e}")
        print("  → Run: ollama serve && ollama pull bge-large")
        exit(1)

    # Build embeddings (this takes ~1-2 mins for 200 movies)
    embeddings, movies = build_corpus_embeddings(MOVIES)

    # Start interactive search loop (no demo queries)
    run_search_loop(embeddings, movies)