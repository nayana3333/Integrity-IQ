"""A small, fictional demo course that exercises every detection signal.

Nine short essays by four fictional students, uploaded in a realistic order:

* Diya's first essay is a close reword of Aarav's  -> **similarity** flag.
* Kabir's last essay is stock-phrase-heavy LLM-style prose -> **AI-text** signal.
* Meera writes three plain, informal essays, then hands in a dense, formal
  one -> **style drift** from her own baseline (a ghostwriting pattern).
* Aarav's second essay and the other first essays are ordinary controls.

All text is invented for this demo; nothing here is real student work.
"""

from __future__ import annotations

from dataclasses import dataclass

DEMO_COURSE_CODE = "DEMO101"
DEMO_COURSE_NAME = "Environmental Science (demo data)"

DEMO_STUDENTS = [
    ("E001", "Aarav Mehta"),
    ("E002", "Diya Nair"),
    ("E003", "Kabir Rao"),
    ("E004", "Meera Iyer"),
]


@dataclass(frozen=True)
class DemoSubmission:
    student_external_id: str
    assignment_title: str
    filename: str
    text: str


DEMO_SUBMISSIONS = [
    DemoSubmission(
        "E001",
        "Assignment 1: Deforestation",
        "aarav_deforestation.txt",
        "Deforestation is the large-scale removal of forests, mostly to make room for farming, cattle "
        "ranching, and expanding towns. When trees disappear, the soil loses the roots that hold it "
        "together, so heavy rain washes fertile topsoil into rivers and causes floods downstream. Forests "
        "also store huge amounts of carbon, and clearing them releases that carbon into the air, which "
        "speeds up global warming. Many animals lose their homes as well, and some species may vanish "
        "before scientists even describe them. Local communities that depend on forests for food, fuel, "
        "and income suffer too. To slow the damage, governments can protect old-growth forests, support "
        "sustainable farming, and reward companies that plant more trees than they cut.",
    ),
    DemoSubmission(
        "E002",
        "Assignment 1: Deforestation",
        "diya_deforestation.txt",
        "Deforestation is the large-scale clearing of forests, mostly to make space for farming, cattle "
        "ranching, and growing towns. When trees disappear, the soil loses the roots that bind it "
        "together, so heavy rainfall washes rich topsoil into rivers and causes floods further "
        "downstream. Forests also hold huge stores of carbon, and removing them releases that carbon "
        "into the atmosphere, which accelerates global warming. Lots of animals lose their habitat as "
        "well, and certain species could die out before researchers even describe them. Communities "
        "that depend on forests for food, firewood, and income are hurt too. To reduce the damage, "
        "governments can protect ancient forests, back sustainable agriculture, and reward firms that "
        "plant more trees than they remove.",
    ),
    DemoSubmission(
        "E003",
        "Assignment 1: Deforestation",
        "kabir_deforestation.txt",
        "I think deforestation is mainly a problem of money. Farmers in poor regions clear land because "
        "they need to eat and sell crops, and big companies cut timber because wood is worth a lot. My "
        "uncle works near a forest reserve in Karnataka and he says illegal logging happens at night "
        "when nobody is watching. The result is that rivers get muddy and the weather feels hotter than "
        "it used to. In my opinion the best fix is giving people another way to earn, like ecotourism or "
        "selling forest honey, so they don't have to cut trees. Rules alone don't work if people are hungry.",
    ),
    DemoSubmission(
        "E004",
        "Assignment 1: Deforestation",
        "meera_deforestation.txt",
        "Forests are very important to me. When I was small, my grandmother used to take me to a "
        "forest near our village every Sunday. I loved the sounds of the birds and the smell of the "
        "wet leaves. We would collect dry sticks and sometimes find mushrooms. Now many of those "
        "trees are gone. People cut them for wood and to build new houses. I think this is really "
        "sad. Last year I went back and I could hardly find the path we used to walk on. The birds "
        "were fewer too. My grandmother said that the forest was like a big family and now the "
        "family is broken.\n\n"
        "I learned in school that trees give us oxygen and clean the air. They also keep the soil "
        "in place so it doesn't wash away when it rains. Without trees the air gets dirty and the "
        "animals have nowhere to live. I saw a monkey near the road once and he looked hungry. It "
        "made me feel bad. I don't think people understand how much we need forests.\n\n"
        "We should plant more trees and stop cutting the old ones. The government can make rules "
        "but we also have to help. Everyone can do something, even kids. I plan to join a tree "
        "planting day at my college this year, and I will ask my friends to come too. If every "
        "student plants one tree it will make a difference. I want my children to see the same "
        "forest that I saw when I was small.",
    ),
    DemoSubmission(
        "E004",
        "Assignment 2: Water pollution",
        "meera_water.txt",
        "Water pollution is a big problem in my city. The lake near my house has foam on it and it "
        "smells really bad. When I was in school we used to see ducks there, but now I don't see "
        "any. I read in the newspaper that factories dump their waste into the lake at night. "
        "People also throw plastic bags and puja flowers there. I think nobody cares about it "
        "anymore.\n\n"
        "Fish die because they can't breathe properly in dirty water. Last month there were "
        "hundreds of dead fish on the bank and the smell was terrible. My mother says we shouldn't "
        "even go near it. I don't think the lake is safe for anyone now, not even the dogs. Some "
        "people still wash clothes there because they don't have other water. That makes me sad "
        "because they can get sick.\n\n"
        "Our teacher said that clean water is a right and I agree with that. The government should "
        "check the factories more often and punish them if they pollute. It's not enough to just "
        "give a warning. We can also stop using so much plastic. I carry a cloth bag now when I go "
        "to the market and my friends laugh at me, but I don't mind.\n\n"
        "If we clean the lake it can be a nice place again. Maybe the college can organise a "
        "cleaning day on a weekend. I would definitely go. Small steps from everyone can make a big "
        "difference, and it has to start somewhere.",
    ),
    DemoSubmission(
        "E004",
        "Assignment 3: Public transport",
        "meera_transport.txt",
        "I take the bus to college every day and it is always crowded. Sometimes I have to stand "
        "for one hour and my bag gets heavy. The bus is also late many times, so I miss my first "
        "class. Last week I was late three days in a row and my teacher got angry. I wish the city "
        "had more buses and maybe a metro like Delhi has.\n\n"
        "Public transport is good because it saves money and it makes less pollution than cars. My "
        "father drives to work and he spends a lot on petrol every month. He also gets stuck in "
        "traffic for so long and comes home tired. If the buses were better he would use them too, "
        "I'm sure about that. My friend Anita says her mother stopped taking the bus because it is "
        "not safe at night. That is a problem too.\n\n"
        "I think the government should add more routes and make the seats cleaner. They should put "
        "lights inside the bus and have a woman conductor in the evening. Then more people would "
        "feel safe and leave their cars at home. The roads would be less crowded and the air would "
        "be cleaner.\n\n"
        "I know it costs a lot of money but I think it is worth it. Everybody uses the roads, so "
        "everybody gets a benefit. I hope that when I start working the city will have a good "
        "metro, and I will not need to wake up so early.",
    ),
    DemoSubmission(
        "E001",
        "Assignment 4: Climate adaptation",
        "aarav_adaptation.txt",
        "Adapting to climate change means preparing for effects we can no longer avoid, such as stronger "
        "storms, longer droughts, and rising seas. In coastal towns, people are building sea walls and "
        "planting mangroves that absorb wave energy. Farmers are switching to crops that need less water "
        "and can survive heat. Cities can add green roofs and open spaces that cool neighbourhoods "
        "during heat waves. All of this costs money, and poorer countries often cannot afford it, so "
        "richer nations should help pay. Adaptation is not a replacement for cutting emissions, but it "
        "protects people while the world slowly changes course.",
    ),
    DemoSubmission(
        "E003",
        "Assignment 4: Climate adaptation",
        "kabir_adaptation.txt",
        "Climate change adaptation is a multifaceted challenge that requires a comprehensive and "
        "coordinated approach. Furthermore, it is important to note that adaptation strategies play a "
        "crucial role in enhancing resilience across various sectors. For instance, governments can "
        "leverage early warning systems to ensure communities are prepared for extreme weather events. "
        "Additionally, investing in sustainable infrastructure fosters long-term stability and "
        "facilitates economic growth. Moreover, community engagement is essential to ensure that "
        "adaptation measures are inclusive and effective. In conclusion, a robust and proactive strategy "
        "will be pivotal in navigating the evolving landscape of climate risks, ultimately safeguarding "
        "both people and ecosystems.",
    ),
    DemoSubmission(
        "E004",
        "Assignment 4: Climate adaptation",
        "meera_adaptation.txt",
        "Climate adaptation, which encompasses the adjustments that societies undertake in "
        "anticipation of or in response to changing climatic conditions, has emerged as an "
        "indispensable complement to mitigation efforts; furthermore, the efficacy of such measures "
        "depends substantially upon institutional capacity, equitable financing, and the "
        "integration of indigenous knowledge systems. Coastal municipalities, for instance, have "
        "implemented managed retreat, mangrove restoration, and elevated infrastructure, whereas "
        "agrarian regions have prioritised drought-resistant cultivars and diversified irrigation "
        "regimes.\n\n"
        "Nevertheless, scholars contend that adaptation without commensurate emissions reductions "
        "merely postpones, rather than resolves, systemic vulnerability. The distributional "
        "consequences are equally salient: low-income populations, which have contributed least to "
        "atmospheric concentrations of greenhouse gases, frequently confront the most severe "
        "exposure while possessing the fewest resources with which to respond. Consequently, "
        "international financing mechanisms, such as the Adaptation Fund established under the "
        "Kyoto Protocol, warrant considerably greater capitalisation and more transparent "
        "governance.\n\n"
        "Technological innovation likewise occupies a pivotal position within contemporary adaptation "
        "strategies. Satellite-based monitoring, probabilistic flood forecasting, and drought-tolerant "
        "crop genetics each enhance the capacity of vulnerable communities to anticipate hazards and to "
        "allocate scarce resources judiciously. Nonetheless, such innovations remain contingent upon "
        "reliable infrastructure, digital literacy, and sustained public investment, none of which can "
        "be presumed in regions where institutional fragility persists.\n\n"
        "Moreover, adaptation planning must be anticipatory rather than reactive; investments in "
        "early-warning systems, resilient water infrastructure, and climate-informed land-use "
        "regulation yield substantial returns relative to the costs of post-disaster recovery. It "
        "is, however, imperative that such planning remain participatory, since locally generated "
        "knowledge often illuminates vulnerabilities that centralised assessments overlook. In "
        "conclusion, a coherent policy framework must reconcile short-term resilience with long- "
        "term decarbonisation objectives, thereby ensuring that present adaptation does not "
        "foreclose future mitigation options.",
    ),
]
